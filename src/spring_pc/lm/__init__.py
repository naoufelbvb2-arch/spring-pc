"""Zero-autograd Sequential Incremental Predictive Coding Causal Transformers (Spring-PC v4.0)."""

from spring_pc.lm.attention import CausalAttnCache, CausalSelfAttention
from spring_pc.lm.embeddings import FrozenQREmbeddings
from spring_pc.lm.ffn import ResidualFFN, ResidualFFNCache
from spring_pc.lm.head import (
    CausalLMHead,
    DendriticReadoutAdapter,
    LMHeadCache,
    ce_nats_to_bpc,
    ce_nats_to_ppl,
)
from spring_pc.lm.ipc import GaussSeidelIPCEngine, IPCRelaxationResult, LMSubBlock
from spring_pc.lm.model import DendriticFFNAdapter, SeqStepMetrics, SpringPCSeqLM
from spring_pc.lm.norms import AnalyticalRMSNorm, RMSNormCache
from spring_pc.lm.tokenizer import UNIFIED_ASCII_VOCAB, CharTokenizer, Tokenizer

__all__ = [
    "AnalyticalRMSNorm",
    "CausalAttnCache",
    "CausalLMHead",
    "CausalSelfAttention",
    "CharTokenizer",
    "DendriticFFNAdapter",
    "DendriticReadoutAdapter",
    "FrozenQREmbeddings",
    "GaussSeidelIPCEngine",
    "IPCRelaxationResult",
    "LMHeadCache",
    "LMSubBlock",
    "RMSNormCache",
    "ResidualFFN",
    "ResidualFFNCache",
    "SeqStepMetrics",
    "SpringPCSeqLM",
    "Tokenizer",
    "UNIFIED_ASCII_VOCAB",
    "ce_nats_to_bpc",
    "ce_nats_to_ppl",
]
