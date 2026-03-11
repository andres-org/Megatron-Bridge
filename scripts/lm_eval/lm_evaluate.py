# Copyright (c) 2023 Alibaba PAI Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from https://github.com/alibaba/Pai-Megatron-Patch

# NOTE: This code was implemented at version megatron 250908, ngc 25.06 container and lm-eval 0.4.9.2

import types
import os
import numpy as np
from typing import List, Optional, Union
from collections.abc import Iterator, Sequence

import torch
import torch.nn.functional as F
import transformers
from tqdm import tqdm

# Megatron Core imports
from megatron.core import mpu
from megatron.core.tensor_parallel.mappings import (
    gather_from_tensor_model_parallel_region,
)
from megatron.training.utils import get_ltor_masks_and_position_ids

# Megatron Bridge imports
from megatron.bridge.training.checkpointing import checkpoint_exists, init_checkpointing_context, load_checkpoint
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.initialize import initialize_megatron, set_jit_fusion_options
from megatron.bridge.training.mixed_precision import get_mixed_precision_config
from megatron.bridge.training.setup import _validate_and_set_vocab_size
from megatron.bridge.training.state import GlobalState
from megatron.bridge.training.tokenizers.tokenizer import build_tokenizer
from megatron.bridge.training.utils.log_utils import setup_logging
from megatron.bridge.models.model_provider import get_model
from megatron.bridge.utils.common_utils import print_rank_0

# lm-eval imports
try:
    from lm_eval import utils
    from lm_eval.api.instance import Instance
    from lm_eval.api.model import TemplateLM
    from lm_eval.api.registry import register_model
    from lm_eval.models.huggingface import HFLM, eval_logger
    from lm_eval.models.utils import (
        Collator,
        _add_special_kwargs,
        clear_torch_cache,
        configure_pad_token,
        get_dtype,
        handle_stop_sequences,
        has_bos_prefix,
        pad_and_concat,
        postprocess_generated_text,
        stop_sequences_criteria,
    )

except ImportError:
    raise ImportError("Please install the lm-eval-harness package")

try:
    from accelerate import (
        find_executable_batch_size,
    )
except ImportError:
    raise ImportError(
        "Accelerate should have been installed when installing lm-eval-harness"
    )


def _no_datasets_provider(train_val_test_num_samples):
    """Dummy dataset provider — eval doesn't need training data."""
    return None, None, None


def _setup_eval(cfg) -> tuple:
    """Initialize Megatron env, build tokenizer + model, load checkpoint weights.

    Returns (state, model_list, tokenizer). No optimizer or scheduler is created.
    """
    if cfg.mixed_precision is not None:
        if isinstance(cfg.mixed_precision, str):
            cfg.mixed_precision = get_mixed_precision_config(cfg.mixed_precision)
        cfg.mixed_precision.finalize()
        cfg.mixed_precision.setup(cfg.model, cfg.optimizer, cfg.ddp)
    cfg.set_data_parallel_size()
    if cfg.comm_overlap is not None:
        cfg.comm_overlap.finalize()
        cfg.comm_overlap.setup(cfg.model, cfg.optimizer, cfg.ddp)

    state = GlobalState()
    state.cfg = cfg

    setup_logging(
        logging_level=cfg.logger.logging_level,
        filter_warning=cfg.logger.filter_warnings,
        modules_to_filter=cfg.logger.modules_to_filter,
        set_level_for_all_loggers=cfg.logger.set_level_for_all_loggers,
    )
    initialize_megatron(cfg=cfg)
    set_jit_fusion_options(cfg.model, cfg.train.micro_batch_size)

    tokenizer = build_tokenizer(cfg.tokenizer)
    cfg.model.vocab_size, cfg.model.should_pad_vocab = _validate_and_set_vocab_size(
        model_vocab_size=cfg.model.vocab_size,
        tokenizer_vocab_size=tokenizer.vocab_size,
    )
    cfg.dataset.tokenizer = tokenizer

    model = get_model(cfg.model, cfg.ddp)
    for m in model:
        m.eval()

    checkpointing_context = init_checkpointing_context(cfg.checkpoint)
    if cfg.checkpoint.load is not None and checkpoint_exists(cfg.checkpoint.load):
        load_checkpoint(state, model, optimizer=None, opt_param_scheduler=None,
                        checkpointing_context=checkpointing_context)
    else:
        print_rank_0(f"WARNING: No checkpoint found at {cfg.checkpoint.load}, using random weights.")

    return state, model, tokenizer


# NOTE: Seems megatron outputs are non-deterministic as there can be a 1 or 2 point difference
# between runs (but for early signals this is enough to iterate faster than always converting to HF).
class EvalHarnessAdaptor(HFLM):
    def __init__(
        self,
        cfg: ConfigContainer,
        pretrained: Optional[
            Union[str, transformers.PreTrainedModel]
        ] = "gpt2",  # gpt2 is used just to set the transformer info that lm_eval will use to "causal"
        max_length: Optional[int] = None,
        batch_size: Optional[Union[int, str]] = 1,
        trust_remote_code: Optional[bool] = False,
        **kwargs,
    ) -> None:
        self.cfg = cfg

        self.state, self._bridge_model, tokenizer = _setup_eval(cfg)

        self.tokenizer = tokenizer
        self.tokenizer.pad_token = self.tokenizer.pad_id
        self.tokenizer.pad_token_id = self.tokenizer.pad_id
        self.tokenizer.eos_token_id = self.tokenizer.eos_id
        self.tokenizer.bos_token_id = self.tokenizer.bos_id

        self.is_main = torch.distributed.get_rank() == 0
        self.adaptive_seq_len = True

        super().__init__(
            pretrained=pretrained,
            batch_size=batch_size,
            trust_remote_code=trust_remote_code,
            max_length=max_length,
            tokenizer=self.tokenizer,
            **kwargs,
        )

    def _create_model(
        self,
        pretrained: str,
        **kwargs,
    ) -> None:
        # Model is already built and loaded by Bridge setup() in __init__.
        # We just need to set self._model for lm_eval's HFLM superclass.
        model_chunks = self._bridge_model
        self._model = model_chunks[0] if isinstance(model_chunks, list) else model_chunks

        def tie_weights(self):
            pass

        self._model.tie_weights = types.MethodType(
            tie_weights, self._model
        )  # superclass calls this, so we stub it out

        self.model.eval()

        return None

    def _create_tokenizer(
        self,
        pretrained: str | transformers.PreTrainedModel,
        tokenizer: str
        | transformers.PreTrainedTokenizer
        | transformers.PreTrainedTokenizerFast
        | None,
        revision: str | None = "main",
        trust_remote_code: bool | None = False,
        use_fast_tokenizer: bool | None = True,
        gguf_file: str | None = None,
        add_bos_token: bool | None = None,
        subfolder: str | None = "",
    ) -> None:
        pass

    def create_model_inputs(self, tokens):
        cfg = self.cfg
        attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
            tokens,
            self.eot_token_id,
            cfg.dataset.reset_position_ids,
            cfg.dataset.reset_attention_mask,
            cfg.dataset.eod_mask_loss,
            eod_mask_loss=True,
            pad_mask_loss=True,
        )

        return (tokens, position_ids, attention_mask), (tokens, loss_mask)

    def _model_call(self, inps, attn_mask=None, labels=None):
        # Update seq length / batch size on the model config so pipeline stages stay in sync
        self.cfg.model.seq_length = inps.shape[1]

        # Get model inputs
        (tokens, position_ids, attention_mask), _ = self.create_model_inputs(inps)

        # Forward pass through the model
        output = self.model(tokens, position_ids, attention_mask)

        if mpu.is_pipeline_last_stage():
            return gather_from_tensor_model_parallel_region(output)[
                ..., : self.tokenizer.vocab_size
            ]
        else:
            return None

    def loglikelihood_rolling(self, requests: List[Instance]) -> List[float]:
        # TODO: Implement caching once we've confirmed the perplexity implementation
        # TODO: automatic batch size detection for vectorization

        loglikelihoods = []
        with torch.no_grad():
            for (string,) in tqdm(requests):
                rolling_token_windows = list(
                    map(
                        utils.make_disjoint_window,
                        utils.get_rolling_token_windows(
                            token_list=self.tok_encode(string),
                            prefix_token=self.prefix_token_id,
                            max_seq_len=self.max_length,
                            context_len=1,
                        ),
                    )
                )

                rolling_token_windows = [(None,) + x for x in rolling_token_windows]

                # TODO: extract out this call so it only gets called once and also somehow figure out partial caching for that
                string_nll = self._loglikelihood_tokens(
                    rolling_token_windows, disable_tqdm=True
                )

                # discard is_greedy result
                string_nll = [x[0] for x in string_nll]

                string_nll = sum(string_nll)
                loglikelihoods.append(string_nll)

        return loglikelihoods

    def _loglikelihood_tokens(self, requests, disable_tqdm=False, override_bs=None):
        disable_tqdm = disable_tqdm if self.is_main else True
        res = []
        res_len = 0  # storing the result length for later
        self.model.eval()

        with torch.no_grad():

            def _collate(x):
                """Defines the key to sort items by length."""
                toks = x[1] + x[2]  # two sequences (input and output?)

                # (longest to shortest, tuple)
                return (-len(toks), tuple(toks))

            def _lookup_one_token_cont(
                req: tuple[tuple[str, str], list[int], list[int]],
            ):
                """Defines the key to group and lookup one-token continuations."""
                # Use with group_by="contexts" (optional)"
                # allows for the creation of a lookup, so we can reuse logits in case of one-token continuations.
                # speeds up some multiple-choice tasks proportionally to the number of choices.
                # groups requests by context+continuation[:-1] and infer on one request/group.

                # req[-2] input context, req[-1] output context (options or text to predict)
                return req[-2] + req[-1][:-1]

            re_ord = Collator(
                requests,
                sort_fn=_collate,  # sort requests from longest to shortest
                group_by=None,
                group_fn=_lookup_one_token_cont,
            )

            # automatic (variable) batch size detection for vectorization
            # pull longest context sample from request
            n_reordered_requests = len(re_ord)
            batch_size = self.batch_size
            batch_fn = None

            chunks = re_ord.get_batched(n=batch_size, batch_fn=batch_fn)
            pbar = tqdm(
                total=len(requests),
                disable=(disable_tqdm or (self.rank != 0)),
                desc="Running loglikelihood requests",
            )
            for chunk in chunks:
                inputs, continuation_lens, input_lens, padding_length = [], [], [], None
                for _, context_enc, continuation_enc in chunk:
                    # when too long to fit in context, truncate from the left (remove left part)
                    input = torch.tensor(
                        (context_enc + continuation_enc)[-(self.max_length + 1) :][
                            :-1
                        ],  # Don't grab the last token
                        dtype=torch.long,
                    ).to(self.device)
                    (input_len,) = input.shape

                    continuation = continuation_enc

                    # since in _collate we make sure length is descending, the longest is always the first one.
                    padding_length = (
                        padding_length if padding_length is not None else input_len
                    )
                    if not self.adaptive_seq_len:
                        padding_length = self.max_length

                    # pad to length
                    input = torch.cat(
                        [
                            input,  # [seq]
                            torch.zeros(
                                padding_length - input_len, dtype=torch.long
                            ).to(input.device),  # [padding_length - seq]
                        ],
                        dim=0,
                    )
                    inputs.append(input.unsqueeze(0))

                    continuation_lens.append(continuation)
                    input_lens.append(input_len)

                logits = self._model_call(
                    torch.cat(inputs, dim=0)
                )  # [batch, seq, vocab]
                res_len += len(
                    chunk
                )  # to do the normalization of logits by length of text
                if logits is not None:
                    multi_logits = F.log_softmax(
                        logits, dim=-1, dtype=self.softmax_dtype
                    ).cpu()  # [batch, seq, vocab]

                    for (
                        cache_key,
                        _,
                        _,
                    ), logits, inp, input_len, continuation_toks in zip(
                        chunk, multi_logits, inputs, input_lens, continuation_lens
                    ):
                        contlen = len(continuation_toks)
                        logits = self._select_cont_toks(
                            logits, contlen=contlen, inplen=input_len
                        ).unsqueeze(0)  # [1, seq, vocab]

                        greedy_tokens = logits.argmax(
                            dim=-1
                        )  # chose from vocab token with highest prob
                        # cont_toks :: [1, seq]
                        continuation_toks = torch.tensor(
                            continuation_toks, dtype=torch.long
                        ).unsqueeze(0)
                        max_equal = (
                            greedy_tokens == continuation_toks
                        ).all()  # how many greedy tokens where equal to answer

                        logits = torch.gather(
                            logits, 2, continuation_toks.unsqueeze(-1)
                        ).squeeze(-1)  # [1, seq]
                        answer = (float(logits.sum()), bool(max_equal))
                        # partial caching
                        res.append(answer)

                        pbar.update(1)

        pbar.close()

        if not mpu.is_pipeline_last_stage():
            # @HACK: To make the eval harness happy on threads that don't have access to the results.
            #        We just randomly generate some data.
            res = [(np.random.rand(), np.random.rand() > 0.5) for _ in requests]

        return re_ord.get_original(res)

    def tok_encode(
        self,
        string: str,
        add_special_tokens: bool | None = None,
        left_truncate_len: int | None = None,
    ) -> List[int]:
        """ """
        # default for None - empty dict, use predefined tokenizer param
        # used for all models except for CausalLM or predefined value
        special_tokens_kwargs = _add_special_kwargs(
            add_special_tokens, self.add_bos_token
        )
        # set add_special_tokens=False if the string already starts with BOS token (in loglikelihood_rolling is added with the prefix_token_id option)
        if add_special_tokens is None and has_bos_prefix(
            string, self.tokenizer.detokenize([self.prefix_token_id])
        ):
            special_tokens_kwargs["add_special_tokens"] = False

        # We are using the huggingface tokenizer from megatron
        encoding = self.tokenizer.tokenize(string, **special_tokens_kwargs)

        # left-truncate the encoded context to be at most `left_truncate_len` tokens long
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]

        return encoding

    def tok_batch_encode(
        self,
        strings: List[str],
        padding_side: str = "left",
        left_truncate_len: int | None = None,
        truncation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # NOTE: This one hasn't been tested yet!

        # Encode each string
        encoded = [self.tokenizer.tokenize(s) for s in strings]

        # Apply truncation if needed
        if left_truncate_len:
            encoded = [seq[-left_truncate_len:] for seq in encoded]

        # Find max length for padding
        max_len = max(len(seq) for seq in encoded)

        # Pad sequences
        input_ids = []
        attention_mask = []
        pad_id = self.tokenizer.pad_id if self.tokenizer.pad_id is not None else 0

        for seq in encoded:
            seq_len = len(seq)
            padding_len = max_len - seq_len

            if padding_side == "left":
                padded_seq = [pad_id] * padding_len + seq
                mask = [0] * padding_len + [1] * seq_len
            else:  # right padding
                padded_seq = seq + [pad_id] * padding_len
                mask = [1] * seq_len + [0] * padding_len

            input_ids.append(padded_seq)
            attention_mask.append(mask)

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(
            attention_mask, dtype=torch.long
        )

    def tok_decode(
        self, tokens: Iterator[List[int]], skip_special_tokens: bool = True
    ) -> str:
        return self.tokenizer.detokenize(tokens)

    def _model_generate(
        self,
        context,
        max_length: int,
        stop: list[str],
        **generation_kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError("Model generate hasn't been implemented yet")

    def generate_until(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[str]:
        raise NotImplementedError("Generate until hasn't been implemented yet")

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Method to apply a chat template to a list of chat history between user and model."""
        from megatron.bridge.training.tokenizers.tokenizer import _HuggingFaceTokenizer
        assert isinstance(self.tokenizer, _HuggingFaceTokenizer)

        try:
            chat_templated = self.tokenizer._tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
                **self.chat_template_args,
            )
        except Exception:
            eval_logger.warning(
                "Failed to apply chat template. Removing the system role in chat history."
            )
            chat_history = [msg for msg in chat_history if msg["role"] != "system"]
            chat_templated = self.tokenizer._tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
                **self.chat_template_args,
            )

        return chat_templated

    def _get_accelerate_args(self, **kwargs) -> dict:
        # NOTE: we don't use accelerate with megatron
        args = super()._get_accelerate_args(**kwargs)
        return args

    def _detect_batch_size(self, requests: Sequence | None = None, pos: int = 0):
        if requests:
            _, context_enc, continuation_enc = requests[pos]
            max_length = len(
                (context_enc + continuation_enc)[-(self.max_length + 1) :][:-1]
            )
            max_context_enc = len(context_enc[-(self.max_length + 1) :])
            max_cont_enc = len(continuation_enc[-(self.max_length + 1) :])
        else:
            max_length = self.max_length
            max_context_enc = max_length
            max_cont_enc = max_length

        # if OOM, then halves batch_size and tries again
        @find_executable_batch_size(starting_batch_size=self.max_batch_size)
        def forward_batch(batch_size: int):
            if self.backend == "seq2seq":
                length = max(max_context_enc, max_cont_enc)
                batched_conts = torch.ones(
                    (batch_size, length), device=self.device
                ).long()
                test_batch = torch.ones((batch_size, length), device=self.device).long()
                call_kwargs = {
                    "attn_mask": test_batch,
                    "labels": batched_conts,
                }
            else:
                call_kwargs = {}
                test_batch = torch.ones(
                    (batch_size, max_length), device=self.device
                ).long()
            for _ in range(5):
                out = F.log_softmax(  # noqa: F841
                    self._model_call(test_batch, **call_kwargs),
                    dim=-1,
                    dtype=self.softmax_dtype,
                )

            return batch_size

        try:
            batch_size = forward_batch()
        except RuntimeError as e:
            if "No executable batch size found" in str(e):
                batch_size = 1
            else:
                raise

        if self.world_size > 1:
            raise NotImplementedError(
                "More than one gpu implementation to get batch size hasn't been implemented"
            )

        clear_torch_cache()
        return batch_size

    def _select_cont_toks(
        self,
        logits: torch.Tensor,
        contlen: int | None = None,
        inplen: int | None = None,
    ) -> torch.Tensor:
        if self.backend == "causal":
            assert contlen and inplen, (
                "Must pass input len and cont. len to select scored logits for causal LM"
            )
            # discard right-padding.
            # also discard the input/context tokens. we'll only score continuations.
            logits = logits[inplen - contlen : inplen]
        elif self.backend == "seq2seq":
            # NOTE: For now we have only checked the causal LM case
            assert False, "Seq2SeqLM loglikelihood hasn't been tested yet"
            assert contlen and not inplen, (
                "Selecting scored logits for Seq2SeqLM requires only cont. len"
            )
            # only discard right-padding.
            # the logits input to this fn only contain decoder-side tokens.
            logits = logits[:contlen]

        return logits
