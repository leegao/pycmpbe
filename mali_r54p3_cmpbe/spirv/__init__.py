"""Grammar-driven SPIR-V binary parser backed by third_party/spirv.core.grammar.json."""
from mali_r54p3_cmpbe.spirv.parser import (
    EXECUTION_MODEL_TO_STAGE,
    SPIRV_MAGIC,
    SpirvGrammar,
    SpirvInstruction,
    SpirvModule,
    SpirvOperand,
    SpirvParseError,
    default_grammar_path,
    load_grammar,
    parse_spirv_bytes,
    parse_spirv_file,
)

__all__ = [
    "EXECUTION_MODEL_TO_STAGE",
    "SPIRV_MAGIC",
    "SpirvGrammar",
    "SpirvInstruction",
    "SpirvModule",
    "SpirvOperand",
    "SpirvParseError",
    "default_grammar_path",
    "load_grammar",
    "parse_spirv_bytes",
    "parse_spirv_file",
]
