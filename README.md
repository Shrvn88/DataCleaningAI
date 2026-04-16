# DataScrub — AI Data Cleaning Agent
### Built with LangGraph + Claude API + Flask

An autonomous AI agent that cleans CSV/Excel files without manual intervention.
Upload a dirty dataset → the agent analyzes, plans, executes, and reflects — then hands you a cleaned file.

---

## 🗺️ LangGraph Agent Architecture

```
[START]
   ↓
[analyze_node]   — LLM reads dataset profile, detects issues (PERCEIVE)
   ↓
[plan_node]      — LLM selects which cleaning tools to apply (DELIBERATE)
   ↓
[execute_node]   — Pandas tools execute each cleaning step (ACT)
   ↓
[reflect_node]   — LLM evaluates results, loops back if needed (REFLECT)
   ↓  ←── conditional loop (max 2 iterations)
[report_node]    — LLM writes a professional cleaning summary
   ↓
[END]
```

---

## 📚 Syllabus Coverage

| Unit | Topic | Where in Project |
|------|-------|-----------------|
| Unit I | LLM as agent core | `cleaner_agent.py` — Claude is the reasoning core |
| Unit I | Perception → Reasoning → Action | analyze → plan → execute nodes |
| Unit I | Reactive + Deliberative hybrid | reflect loop = deliberative; tool execution = reactive |
| Unit II | Goal-based agent | Agent's goal: clean the data |
| Unit II | Workflow orchestration | LangGraph StateGraph with edges |
| Unit II | Frameworks (LangGraph) | Full LangGraph implementation |
| Unit III | Self-improving + reflection | `reflect_node` loops back if quality insufficient |
| Unit III | API & tool integration | Pandas tools called from agent |
| Unit III | Prompt engineering | Each node uses carefully designed prompts |
| Unit III | Error handling | try/except in execute, fallback plan in plan_node |
| Unit IV | Business process automation | Automates data cleaning for data scientists |

---

## 🚀 Setup & Run

### 1. Clone and install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your API key
```bash
cp .env.example .env
# Edit .env and paste your ANTHROPIC_API_KEY
```

### 3. Run the app
```bash
python app.py
```

### 4. Open browser
```
http://localhost:5000
```

---

## 🧹 Cleaning Capabilities

The agent can detect and fix:

| Tool | What It Does |
|------|-------------|
| `remove_duplicates` | Drops exact duplicate rows |
| `handle_missing_values` | Fills numeric → median, categorical → mode, drops cols >60% missing |
| `fix_data_types` | Converts string columns that should be numeric/boolean |
| `clean_text_columns` | Strips whitespace, normalizes spacing, title-cases labels |
| `remove_outliers` | Clips extreme values using IQR method |
| `standardize_dates` | Converts messy date strings to YYYY-MM-DD |

---

## 📁 Project Structure

```
data-cleaning-agent/
│
├── app.py                     # Flask web server
├── agent/
│   ├── cleaner_agent.py       # LangGraph StateGraph agent
│   └── tools.py               # Pandas cleaning tool functions
├── templates/
│   └── index.html             # Frontend UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔑 Key Design Decisions

- **LangGraph StateGraph**: Each node is a clear agent role (analyze/plan/execute/reflect/report)
- **Annotated state with operator.add**: Cleaning logs accumulate automatically across iterations
- **Conditional edges**: The reflect node routes back to plan or forward to report dynamically
- **JSON serialization**: DataFrames stored as JSON strings in agent state (LangGraph requires serializable state)
- **Session-based download**: Cleaned file stored in memory, downloaded via session ID
