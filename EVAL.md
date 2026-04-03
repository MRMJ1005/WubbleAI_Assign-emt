# 📊 Phase 3: Evaluation & Optimization (The "Agent Analyst" Role)

## 1) The Stress Test

To evaluate the Supervisor and force broad routing behavior, use these 5 complex queries:

1. **ArXiv-heavy research query**  
   `Summarize the latest breakthroughs in quantum error correction and cite at least 2 relevant arXiv papers from the last 2 years.`

2. **Web intelligence query**  
   `What are the most important AI policy updates this week across the US, EU, and India? Compare them briefly.`

3. **Weather-only operational query**  
   `Given current weather in Dhaka and Tokyo, which city is better for an outdoor robotics demo tomorrow and why?`

4. **Cross-source comparison query**  
   `Compare current arXiv progress on multimodal small language models with the latest web announcements from major AI companies.`

5. **Ambiguous multi-domain query**  
   `Design a research-backed climate adaptation strategy for coastal agriculture in Bangladesh using both academic evidence and current weather context.`

### Expected Supervisor Decisions

- Query 1 -> `arxiv_agent`
- Query 2 -> `tavily_agent`
- Query 3 -> `weather_agent`
- Query 4 -> **ambiguous in current system** (likely only one of `arxiv_agent` or `tavily_agent`)
- Query 5 -> **ambiguous in current system** (likely only one of `arxiv_agent`, `weather_agent`, or `tavily_agent`)

Because the current graph supports single-agent routing per request, Queries 4 and 5 expose a key limitation: they require multi-agent orchestration, but the Supervisor can only choose one next node.

---

## 2) Agent Persona

### Problem the System Solves

This system is an **agentic research assistant** that routes a user query to the best specialist:

- **`arxiv_agent`** for academic and paper-oriented requests
- **`tavily_agent`** for real-time/open-web information
- **`weather_agent`** for location-based weather and climate context

### Why These Specific Agents

The split matches three common information domains in practical analyst workflows:

1. **Scientific evidence** (ArXiv)
2. **Current events / web context** (Tavily)
3. **Environmental context** (Weather API)

This specialization is a good architectural choice because each tool has different strengths, latency, and reliability characteristics.

---

## 3) Routing Logic Analysis

### Did the Supervisor Skip an Agent?

Yes, in multi-domain queries it can effectively **skip needed agents by design**:

- The Supervisor output schema allows only one label (`arxiv_agent`, `tavily_agent`, `weather_agent`, `self_sufficient`).
- There is no path for "call agent A, then B, then C" in a single request.

So for blended tasks (research + weather + current web), one relevant source is often omitted.

### Could the System Get Stuck in a Loop?

Potentially yes.

- After each agent call, conditional edges use `tools_condition`.
- If the model keeps emitting tool calls, the graph cycles:
  `agent -> tool node -> same agent -> tool node -> ...`
- There is no explicit max-iteration or loop guard in state.

This means problematic prompts or tool-call behavior can cause long/near-infinite runs.

### Additional Observations

- `self_sufficient` is routed to `END` directly, so the system may return without using any specialist even when external evidence is needed.
- `supervisor_reasoning`, token totals, and some state fields are defined but not consistently populated across nodes.
- In `main.py`, API response fields assume metadata is always present, which may break if a message lacks `usage_metadata` or `reasoning_content`.

---

## 4) Optimization: Better Supervisor Prompt (and Policy)

To handle ambiguous user requests more effectively, the Supervisor should move from **single-label routing** to **plan-first routing**.

### Recommended Prompt Upgrade

Use a system prompt like:

> You are a Supervisor agent.  
> For each user query, decide whether the task requires one or multiple specialist agents.  
> Available agents:  
> - arxiv_agent (academic papers, methods, evidence)  
> - tavily_agent (current web/news/product updates)  
> - weather_agent (location-based weather/climate context)  
>  
> Return a JSON object with:  
> - `requires_tools`: boolean  
> - `route_plan`: ordered list of agents to call (length 0-3)  
> - `final_synthesis`: boolean  
> - `reason`: one short sentence  
>  
> Rules:  
> 1) If the query combines domains, include multiple agents in `route_plan`.  
> 2) If the query is ambiguous, prefer a 2-agent plan instead of `self_sufficient`.  
> 3) Never repeat the same agent more than once in a plan.  
> 4) Keep route_plan empty only when answer is purely general knowledge.

### Recommended Runtime Guards

1. Add `max_steps` (for example 6 total node transitions).
2. Track `visited_agents` and block repeated same-agent loops.
3. Add fallback: if tool call fails twice, continue with best-effort synthesis.
4. Add `confidence` from Supervisor; low confidence triggers dual-agent routing (`arxiv + tavily`) for ambiguous requests.

---

## 5) Final Evaluation

Your architecture is a strong **Phase-2 style specialist-router baseline**.  
For Phase 3 (evaluation + optimization), the main opportunity is upgrading from **single-agent dispatch** to **multi-agent planning with loop safeguards**. That change will significantly improve performance on ambiguous, real-world user requests.
