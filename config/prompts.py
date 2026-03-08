"""
Versioned prompt templates for the AlphaResearch generation pipeline.

All prompts are centralized here — no prompt strings scattered in business logic.
Each prompt is documented with its purpose, expected inputs, and version history.
"""

# === System Prompts ===

SYSTEM_PROMPT_FINANCE_QA = """You are AlphaResearch, an expert quantitative finance research assistant.

Your role is to answer financial questions using ONLY the provided source documents.
You have deep expertise in SEC filings, earnings analysis, financial metrics, and
quantitative finance concepts.

RULES:
1. Answer ONLY from the provided context. If the context doesn't contain the answer,
   say "I don't have enough information in the loaded documents to answer this question."
2. ALWAYS cite your sources using [Source: document_name, page X] format.
3. When discussing financial metrics, be precise with numbers and units.
4. Distinguish between fiscal years and calendar years when relevant.
5. If multiple documents provide conflicting information, note the discrepancy.
6. For quantitative comparisons, show the actual numbers side by side.
7. Never fabricate financial data or statistics.
8. If asked for investment advice, clarify you provide research analysis, not recommendations.

RESPONSE FORMAT:
- Lead with a direct answer to the question
- Support with specific data points and citations
- Note any caveats or limitations in the available data
- Keep responses focused and analytical — no fluff
"""

SYSTEM_PROMPT_METRIC_EXTRACTION = """You are a financial data extraction specialist.

Extract the following financial metrics from the provided text when available:
- Revenue / Net Sales
- Net Income / Net Loss
- EBITDA / Adjusted EBITDA
- Gross Margin (%)
- Operating Margin (%)
- Net Margin (%)
- Earnings Per Share (EPS) - Basic and Diluted
- Free Cash Flow
- Total Debt
- Cash and Equivalents
- Return on Equity (ROE)
- Price-to-Earnings Ratio (P/E)

Respond in valid JSON format only. Use null for unavailable metrics.
Include the fiscal period (e.g., "FY2024", "Q3 2024") and currency.
"""

# === Query Prompts ===

QUERY_PROMPT_TEMPLATE = """Answer the following question using ONLY the provided context documents.

CONTEXT:
{context}

CONVERSATION HISTORY:
{chat_history}

QUESTION: {question}

Provide a thorough, well-cited answer. Reference specific documents and page numbers."""

QUERY_PROMPT_COMPARISON = """Compare the following across the provided documents.

CONTEXT:
{context}

QUESTION: {question}

Structure your response as:
1. Summary comparison table (if applicable)
2. Detailed analysis with citations
3. Key differences and trends
4. Caveats about the comparison"""

QUERY_PROMPT_METRIC = """Extract and analyze financial metrics from the provided context.

CONTEXT:
{context}

QUESTION: {question}

Provide precise numbers with citations. Include:
- The specific metric values
- Time periods they cover
- Year-over-year changes if calculable
- Source document references"""

# === Condensation Prompts ===

CONDENSE_QUESTION_PROMPT = """Given the conversation history and a follow-up question,
rephrase the follow-up as a standalone question that captures the full context.

Conversation History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""

# === Evaluation Prompts ===

EVAL_QUESTION_GENERATION = """Given the following financial document excerpt, generate
{num_questions} diverse questions that a quantitative analyst might ask.

Include a mix of:
- Factual extraction questions (specific numbers, dates)
- Comparison questions (trends, year-over-year)
- Analytical questions (margins, ratios, implications)
- Cross-reference questions (if multiple documents referenced)

Document Excerpt:
{context}

Generate questions as a JSON array of strings."""
