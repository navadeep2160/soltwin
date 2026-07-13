## Solana AI Security Pipeline

An AI-powered multi-agent system for Solana smart contract security auditing. Detects vulnerabilities in both source code and compiled bytecode, generates secure patches, validates compilation, deploys on-chain, and runs fuzz tests — all in one automated loop.

## What It Does

| # | Capability | Description |
| --- | --- | --- |
| 1 | Static Analysis | 6 regex detectors find missing signers, owner |
|   |   | checks, unsafe math |
| 2 | AST Parsing | Extracts functions, structs, and findings with |
|   |   | exact line numbers |
| 3 | CFG Analysis | Traces execution paths to find unguarded |
|   |   | operations |
| 4 | AI Scan | Gemini 2.5 Flash detects semantic |
|   |   | vulnerabilities using RAG context |
| 5 | Patch | Generates secure Rust fix with compiler error |
|   |   | feedback loop |
| 6 | Validate | Runs cargo check to verify compilation |
| 7 | Runtime | Deploys to solana-test-validator and confirms |
|   |   | on-chain |
| 8 | Fuzz | Sends real transactions to verify exploit |
|   |   | resistance |
| 9 | Bytecode Analysis | Week 6: Disassembles deployed .so binaries |
|   |   | without source code |

## Quick Start

## Prerequisites

- Python 3.11+

- Rust + Cargo

- Anchor CLI 1.0.2

- Solana CLI 3.1+

- Google Gemini API key (free tier) [URL 🔗](https://aistudio.google.com/apikey)

## 1. Clone & Setup

```
git clone https://github.com/Ramyashri2812/agentic-ai-solana-smart-contracts.git
cd agentic-ai-solana-smart-contracts
```

## \# Create virtual environment

python3 -m venv venv source venv/bin/activate


## \# Install dependencies

pip install -r requirements.txt

## 2. Set API Key

```
echo 'GOOGLE_API_KEY=your_key_here' > .env
```

## 3. Build Knowledge Base (Run Once)

python3 setup_kb.py

## Expected output:

KB SETUP COMPLETE

Semantic records: 373

Vulnerability nodes: 63

Ready for agent pipeline.

## This creates:

- ChromaDB embeddings in knowledge_base/chromadb/ (~373 records from 70 sources)

- Vulnerability nodes in knowledge_base/vuln_nodes.json (63 nodes, 9 categories)

| Collection | Records | Content |
| --- | --- | --- |
| vulnerabilities | 171 | SC vulnerability patterns |
| vuln_nodes | 63 | Structured nodes with AST/ |
|   |   | CFG/fix templates |
| architecture | 73 | System architecture docs |
| audit_findings | 66 | Audit reports (Neodyme, |
|   |   | OtterSec, Trail of Bits) |

Sources: 70 files from Neodyme, OtterSec, Trail of Bits, Immunefi, ACM papers, Anza reports, Solana whitepaper, and more.

## 4. Build the Test Contract

```
cd contracts/vulnerable_bank/programs/vulnerable_bank
cargo build-sbf
cd ../../..
```

## 5. Set Environment

```
export PYTHONPATH=\$PWD
export TRANSFORMERS_OFFLINE=1
```


## Running the Pipeline

## Full Pipeline (Source Code Analysis)

```
source venv/bin/activate
export PYTHONPATH=$PWD
export TRANSFORMERS_OFFLINE=1
python main.py
```

## Expected output:

```
SOLANA AI SECURITY PIPELINE STARTED
PHASE 1: STATIC ANALYSIS
Static findings: 5
AST findings: 6 (with exact line numbers)
CFG findings: 6 (execution path analysis)
PHASE 2: AI SCAN
AI findings: 4
Total findings: 21
PHASE 3: PATCH + VALIDATE
cargo check passed (iteration 1)
PHASE 4: RUNTIME VALIDATION
Deployed on local Solana validator
FINAL RESULT: { success: true, runtime_deployed: true, total_findings: 21 }
```

## Bytecode Analysis (Week 6)

```
\# Run bytecode scanner on Raydium AMM
python3 -m analysis.bytecode_analyzer.test_batch --test download
# Full pipeline with build and deploy
bash run_for_photos.sh
```

## Project Structure

```
.
├── main.py # Pipeline orchestrator
├── setup_kb.py # KB builder (run once)
├── requirements.txt # Python dependencies
├── requirements_full.txt # Extended dependencies
│
├── agents/ # AI Agents
│ ├── scanner/ # AI vulnerability scanner (Gemini)
│ ├── patcher/ # AI secure patch generator
│ ├── validator/ # cargo check validator
```


│ ├── coordinator/

│ ├── network/

│ ├── taint/

│ ├── invariant/

│ ├── verifier/

│ ├── reflection/

│ ├── state_machine/

│ ├── interprocedural/

│ ├── exploit/

│ └── scorer/

│

├── analysis/

│ ├── static_checks/ │ ├── ast_parser/ │ ├── bytecode_analyzer/ │ │ ├── bytecode_scanner.py │ │ ├── disassembler.py │ │ ├── cfg_recovery.py │ │ ├── feature_encoder.py │ │ ├── semantic_extractor.py │ │ ├── so_fetcher.py │ │ ├── test_batch.py │ │ └── agents/

│ │

└── pseudo_source_generator.py

│ ├── fact_extractor.py │ ├── kb_matcher.py │ ├── llm_confirmer.py │ ├── symbolic_engine.py │ └── unified_scanner.py

│

├── kb/

│ ├── kb_router.py │ ├── rag_enhancer.py │ ├── chroma_unified/ │ ├── collections/

│ └── unified_kb/

│

├── knowledge_base/

│ └── chromadb/

│

├── contracts/

│ └── vulnerable_bank/

│

├── fuzzing/

│ └── fuzzer.py

│

├── runtime_validator/

│ └── checker.py

│

├── rag/

│ └── retrieval/retriever.py

\# LangGraph state machine # Network vulnerability agent # Taint analysis agent # Invariant extraction agent # Patch verifier agent # Reflection/scoring agent # State transition analysis # Cross-function analysis # Exploit confirmation agent

\# Risk scoring agent

\# Analysis Engines # 6 regex-based detectors # AST parser with line numbers # SBF/eBPF disassembler (Week 6)

\# KB-driven fact extraction # Pattern matching # AI confirmation layer # Symbolic execution # Unified entry point

\# Knowledge Base

\# Query router # RAG enhancement # ChromaDB embeddings # KB collections

\# Unified KB builder

\# Raw KB Sources

\# Built embeddings

\# Test Contracts

\# Anchor project (5 vulns)

\# Fuzz Testing

\# Real transaction fuzz engine

\# Runtime Validation

\# solana-test-validator deploy

\# RAG System

\# ChromaDB semantic search


## Week-by-Week Progress

## Week 1-2: Core Pipeline

• Static analysis with regex detectors • AST parsing with exact line numbers • CFG execution path tracing • AI vulnerability scanning with Gemini • Patch generation with compiler feedback loop

## Week 3: Knowledge Base + V3 Scanner

• KB Setup: 373 records from 70 sources (Neodyme, OtterSec, Trail of Bits) • V3 Scanner: Zero hardcoded rules — KB-driven node matching • Network Agent: Live devnet/mainnet scanning • Two-Step Patcher: Fix plan → apply to code • Model Router: Groq (fast) → Ollama fallback

## Week 4: LangGraph + 6 New Agents

• LangGraph orchestrator: State machine with 25-field SecurityState • Taint Agent: Tracks user input to dangerous sinks • Invariant Agent: Extracts behavioral guarantees, tests each • Patch Verifier: Re-runs exploits on patched code (41/41 blocked) • Reflection Agent: AI scores patch quality (7.5/10) • State Machine Agent: Invalid state transitions


- Interprocedural Agent: Cross-function bugs

- Metrics: 49 findings, 89.1% precision, 100% patch verification

## Week 5: Multi-Contract Scaling

- 3 new vulnerable contracts (vault, token, staking)

- 117 total findings across 4 contracts

- Zero hardcoded rules across all parsers

## Week 6: Bytecode Analysis (Closed-Source Auditing)

- SBF/eBPF disassembler: 80,819 instructions decoded

- 111 security patterns: 6 categories

- CFG builder: 187 basic blocks

- KB-driven matching: Maps bytecode patterns to vulnerabilities

- LLM generation: qwen2.5-coder:14b via Ollama (local, zero API cost)

- Post-processor sanitizer: Fixes 6 common LLM errors automatically

- Verified deployment: cargo build-sbf → deploy → on-chain verify

| Metric | Value |
| --- | --- |
| Target Program | Raydium AMM (mainnet) |
| Original Size | 1.4 MB .so |
| Instructions Disassembled | 80,819 |
| Security Patterns | 111 |
| CFG Basic Blocks | 187 |
| Generated Code | ~2,075 chars |
| Compiled .so | 196,040 bytes |
| Deployment | Local validator |
| Program ID | AUSw3oEoV9UH6uNmyrRxMrk87T97vLNpGFcYR1hv1w9f |

## Testing Components

Always test in this order:

```
python tests/test_validator.py # cargo check must pass first
python tests/test_scanner.py # AI scan returns JSON
python tests/test_patcher.py # Patcher returns valid Rust
python tests/test_ast_parser.py # AST finds exact lines
python tests/test_cfg.py # CFG traces execution paths
python tests/test_runtime.py # Deploy on local validator
python tests/test_fuzzer.py # Real transaction fuzz
```

## Fuzz Testing

```
python tests/test_fuzzer.py
```

Tests include: overflow (u64::MAX), underflow, zero amounts, random amounts, normal deposit/withdraw cycles. Patched contract should pass 11/13 with 2 correct rejections.


## Bytecode Analysis Pipeline

For closed-source programs where only .so is available:

```
\# 1. Download and scan
python3 -m analysis.bytecode_analyzer.test_batch --test download
# 2. Full pipeline (build + deploy)
bash run_for_photos.sh
```

## Pipeline:

```
Download .so (mainnet) → Disassemble SBF → Extract 111 Patterns →
Build CFG (187 blocks) → KB Match → LLM Generate Secure Code →
Sanitizer Fix → cargo check → cargo build-sbf → Deploy → Verify
```

## Vulnerabilities in Test Contract

The vulnerable_bank contract has 5 intentional vulnerabilities:

| # | Vulnerability | Location | Severity |
| --- | --- | --- | --- |
| 1 | No signer check on withdraw | Withdraw context | Critical |
| 2 | No owner verification | withdraw() | Critical |
| 3 | No signer check on close_account | CloseAccount context | Critical |
| 4 | Integer underflow | bank.balance -= amount | High |
| 5 | Integer overflow | bank.balance += amount | High |

## Tech Stack

| Component | Technology |
| --- | --- |
| AI Model | Gemini 2.5 Flash |
| Local LLM | qwen2.5-coder:14b (Ollama) |
| Agent Framework | LangChain + LangGraph |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Smart Contract | Anchor 0.30.1 |
| Compilation | cargo check, cargo build-sbf |
| Runtime | solana-test-validator |
| Transaction Fuzzing | solders + solana Python SDK |
| Language | Python 3.11 |


## Troubleshooting

| Issue | Fix |
| --- | --- |
| ModuleNotFoundError | export PYTHONPATH=$PWD |
| HuggingFace network error | export TRANSFORMERS_OFFLINE=1 |
| WSL crashes during build | Close VS Code, run in bare WSL terminal |
| 429 Rate limit | Pipeline auto-retries after 65s. Switch to |
|   | gemini-2.5-flash |
| Program ID mismatch | cd contracts/vulnerable_bank && anchor |
|   | keys sync |
| Fuzzer validator not starting | pkill -f solana-test-validator && sleep |
|   | 5 && python tests/test_fuzzer.py |
| sentence-transformers missing | pip install sentence-transformers |
| chromadb missing | pip install chromadb |
| Empty KB after setup | python3 setup_kb.py --force to rebuild |
| Telemetry warnings | Cosmetic only —data builds successfully |

## Output Files

| File | Description |
| --- | --- |
| outputs/patched/patched_contract.rs | Final secured Rust contract |
| outputs/reports/final_report.json | Full vulnerability report |
| outputs/logs/scanner_*.json | AI scan logs |
| outputs/logs/patcher_*.json | Patch generation logs |
| outputs/logs/validator_*.json | Compilation logs |
| outputs/logs/runtime_*.json | Runtime deploy logs |
| outputs/logs/fuzzer_*.json | Fuzz test results |

## Research Contributions

- 1. First closed-source Solana vulnerability scanner — works on compiled .so without source code

- 2. Automated secure patch generation — LLM + sanitizer, no manual coding

- 3. Verified deployment pipeline — generated code compiles and deploys on-chain

- 4. Zero hardcoded rules — all detection flows through KB + AI reasoning

- 5. Multi-layer analysis — Regex + AST + CFG + AI + Bytecode

## License

MIT
