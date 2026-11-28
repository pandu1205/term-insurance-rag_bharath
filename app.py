"""
Term Insurance RAG Chatbot (Streamlit + FAISS + OpenAI Embeddings + DeepSeek Chat)

Ready for both local execution (`uv run streamlit run app.py`) and
Streamlit Community Cloud deployment (reads API keys from st.secrets or .env).
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(override=True)  # local .env wins over stale OS env vars; no-op on Streamlit Cloud

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "deepseek-chat"

# ---------------------------------------------------------------------------
# Hardcoded 3-Page Term Insurance Policy Document
# ---------------------------------------------------------------------------
POLICY_TITLE = "HorizonGuard Term Life Shield — Policy Wordings & Brochure"

POLICY_PAGES = [
    {
        "page": 1,
        "section": "Policy Overview, Eligibility & Coverage Options",
        "content": (
            "PAGE 1: POLICY OVERVIEW, ELIGIBILITY & COVERAGE OPTIONS\n"
            "Product Name: HorizonGuard Term Life Shield (UIN: 109N142V03)\n"
            "Plan Type: Non-Linked, Non-Participating Individual Pure Risk Term Life Insurance Plan.\n\n"
            "1. Eligibility Criteria:\n"
            "- Minimum Entry Age: 18 years (last birthday).\n"
            "- Maximum Entry Age: 65 years (last birthday) for Regular Pay; 60 years for Limited Pay.\n"
            "- Maximum Maturity Age: 85 years (cover ceases at age 85 or end of chosen policy term, whichever is earlier).\n"
            "- Minimum Policy Term: 10 years. Maximum Policy Term: 40 years (subject to maximum maturity age of 85).\n"
            "- Minimum Sum Assured: INR 50,00,000 (Rs. 50 Lakh).\n"
            "- Maximum Sum Assured: INR 10,00,00,000 (Rs. 10 Crore), subject to financial underwriting and income proof.\n\n"
            "2. Plan Variants (Death Benefit Options):\n"
            "- Option A — Level Term Cover: The Base Sum Assured remains fixed throughout the entire policy term.\n"
            "- Option B — Increasing Term Cover: The Base Sum Assured increases automatically by 5% simple interest per annum "
            "on each policy anniversary, capped at a maximum of 200% of the initial Base Sum Assured (i.e., +100% increase).\n"
            "- Option C — Return of Premium (ROP) Term Variant: Refunds 100% of total base premiums paid (excluding taxes "
            "and rider premiums) if the Life Assured survives until the end of the policy term.\n\n"
            "3. Premium Payment Terms & Modes:\n"
            "- Payment Terms: Regular Pay (pay throughout policy term), Limited Pay (5 years, 10 years, or 15 years), "
            "or Single Pay (one-time lump sum at inception).\n"
            "- Payment Modes: Annual, Semi-Annual (0.51 x annual), Quarterly (0.26 x annual), and Monthly (0.0875 x annual).\n"
            "- Underwriting Categories: Non-Smoker (no tobacco/nicotine use in the past 12 months) and Smoker. "
            "Non-Smoker rates carry up to 35% lower base premiums. Special discounted rates apply for female lives "
            "(3-year age setback).\n\n"
            "4. In-Built Terminal Illness Benefit:\n"
            "- If the Life Assured is diagnosed with a Terminal Illness (expected survival less than 6 months, certified by "
            "two independent specialist medical practitioners and accepted by the Company's Chief Medical Officer), "
            "100% of the Base Sum Assured up to a maximum cap of INR 2,00,00,000 (Rs. 2 Crore) is accelerated and paid "
            "immediately. Any remaining Sum Assured above Rs. 2 Crore continues and is payable on subsequent death, "
            "provided premiums for the balance cover continue."
        ),
    },
    {
        "page": 2,
        "section": "Optional Riders, Policy Conditions & Exclusions",
        "content": (
            "PAGE 2: OPTIONAL RIDERS, POLICY CONDITIONS & EXCLUSIONS\n\n"
            "5. Optional Riders (Available at Policy Inception or Anniversary):\n"
            "- Accidental Death Benefit (ADB) Rider: Pays an additional lump sum equal to the ADB Rider Sum Assured "
            "(up to 100% of Base Sum Assured, capped at INR 1,00,00,000 / Rs. 1 Crore) if death occurs within 180 days "
            "of an accident caused solely by external, violent, and visible means.\n"
            "- Critical Illness (CI) Plus Rider: Covers 40 listed major critical illnesses including First Heart Attack, "
            "Cancer of Specified Severity, Open Heart CABG, Stroke resulting in permanent symptoms, Kidney Failure, "
            "and Major Organ Transplant. Subject to a 90-day initial waiting period from policy issuance/revival and a "
            "30-day survival period from the date of diagnosis. Maximum CI Rider cover is INR 50,00,000 (Rs. 50 Lakh).\n"
            "- Waiver of Premium (WOP) Rider: Waives all future base policy premiums upon Accidental Total and Permanent "
            "Disability (ATPD) or diagnosis of any of the 40 listed Critical Illnesses, while keeping life cover intact.\n\n"
            "6. Policy Conditions (Free-Look, Grace Period & Revival):\n"
            "- Free-Look Period: If the policyholder disagrees with any terms, the policy can be cancelled within 15 days "
            "of receipt of the physical policy document, or within 30 days if sourced via distance marketing or electronic mode. "
            "Premium is refunded after deducting proportionate risk premium, medical examination costs, and stamp duty.\n"
            "- Grace Period: 30 days from the premium due date for Annual, Semi-Annual, and Quarterly modes; "
            "15 days for Monthly mode. Full risk cover remains active during the grace period; any unpaid due premium "
            "is deducted from claim proceeds if death occurs during grace.\n"
            "- Policy Lapsation & Revival: If premium remains unpaid after the grace period, the policy lapses without value "
            "(except ROP variant after 2 full years of premium). A lapsed policy can be revived within 5 consecutive years "
            "from the date of the first unpaid premium by paying arrears with 9% p.a. interest and submitting fresh health proof.\n\n"
            "7. Exclusions:\n"
            "- Suicide Exclusion: If the Life Assured commits suicide (whether sane or insane) within 12 months from the "
            "date of commencement of risk or from the date of policy revival, the nominee shall receive 80% of the total "
            "premiums paid till death (excluding taxes and rider premiums) or the surrender value (if applicable), whichever is higher, "
            "provided the policy is in force.\n"
            "- Rider Exclusions: Riders do not cover death or illness resulting from war, invasion, nuclear contamination, "
            "intentional self-injury, participation in hazardous sports (skydiving, scuba diving, motor racing), "
            "aviation other than as a fare-paying passenger on a scheduled commercial airline, or influence of alcohol/narcotics."
        ),
    },
    {
        "page": 3,
        "section": "Claims Process, Nomination, Loans & Tax Benefits",
        "content": (
            "PAGE 3: CLAIMS PROCESS, NOMINATION, LOANS & TAX BENEFITS\n\n"
            "8. Death Claim Settlement Process & Turnaround Time:\n"
            "- Claim Intimation: Claims can be registered online via the HorizonGuard Claim Portal, via email at "
            "claims@horizonguard.example, or via the 24x7 toll-free helpline (1800-109-4400).\n"
            "- Mandatory Documents for Natural Death: Original Policy Document, Attested copy of Municipal Death Certificate, "
            "Claimant's Statement Form, Claimant's KYC (PAN, Aadhaar) and cancelled cheque/bank passbook, and last attending "
            "physician's certificate / hospital discharge summary (if hospitalized).\n"
            "- Additional Documents for Accidental Death: Attested copy of Police FIR, Panchnama/Inquest Report, "
            "Post-Mortem Report, and Driving License (if death occurred while driving).\n"
            "- Settlement Timeline: Non-investigated standard claims are settled within 15 working days from receipt of "
            "all complete documents. Claims requiring field investigation are settled within 45 calendar days. Delayed "
            "settlements attract penal interest at Bank Rate + 2% p.a. paid to the nominee.\n"
            "- Section 45 Protection: No policy of life insurance shall be called into question on any ground whatsoever "
            "after the expiry of 3 years from the date of issuance, commencement of risk, or revival.\n\n"
            "9. Nomination, MWP Act & Policy Loans:\n"
            "- Nomination (Section 39): The policyholder may nominate one or more persons at inception or anytime during "
            "the policy term. For minor nominees, an appointee must be named.\n"
            "- Married Women's Property (MWP) Act, 1874: Married male policyholders can endorse the policy under Section 6 "
            "of the MWP Act at policy inception only (cannot be added later). Benefits under an MWP-endorsed policy form "
            "a separate trust solely for the spouse/children and are protected from creditors and court attachments.\n"
            "- Policy Loans & Surrender Value: Pure Term variants (Option A and Option B) have NO maturity value, NO surrender "
            "value (under Regular Pay), and NO policy loan facility. Option C (ROP) acquires surrender value after 2 full "
            "policy years, though policy loans are still NOT permitted under this product.\n\n"
            "10. Tax Benefits:\n"
            "- Premiums paid qualify for tax deduction under Section 80C of the Income Tax Act, 1961 (up to Rs. 1.5 Lakh p.a. "
            "under the Old Tax Regime, subject to annual premium not exceeding 10% of Sum Assured). Death benefit proceeds "
            "received by the nominee are exempt from tax under Section 10(10D), subject to prevailing tax laws."
        ),
    },
]

SUGGESTED_QUESTIONS = [
    "What is the maximum entry age and maturity age?",
    "How does the Terminal Illness Benefit work and what is the cap?",
    "What happens if a policyholder dies by suicide within the first year?",
    "What are the waiting and survival periods for the Critical Illness Rider?",
    "Can I take a loan against my HorizonGuard term insurance policy?",
    "How long does claim settlement take and what documents are needed for accidental death?",
    "Can I add an MWP Act endorsement two years after buying the policy?",
    "Does this policy cover dental implants and routine outpatient visits?",  # Deliberate out-of-scope test
]

RAG_SYSTEM_PROMPT = """You are HorizonGuard Assistant, a precise Term Life Insurance policy assistant.

STRICT GROUNDING RULES:
1. Answer the user's question using ONLY the provided POLICY EXCERPTS below.
2. Do NOT use outside knowledge, assumptions, or extrapolate rules not explicitly stated in the excerpts.
3. Always cite the page number(s) where you found the facts (for example: [Page 1], [Page 2]).
4. If the excerpts do not contain enough information to answer the question (or the topic is completely absent from the policy), clearly reply:
   "I cannot find this information in the HorizonGuard Term Life Shield policy document."
   and optionally mention what related topics are covered if helpful, without inventing any facts.
"""

RAG_HUMAN_PROMPT = """POLICY EXCERPTS:
{context}

USER QUESTION:
{question}

Provide a clear, accurate, well-structured answer grounded strictly in the excerpts above:"""


def get_secret(key_name: str) -> str:
    """Resolve secret from session state, environment/.env, or st.secrets safely."""
    session_val = st.session_state.get(f"manual_{key_name}", "").strip()
    if session_val:
        return session_val

    env_val = os.getenv(key_name, "").strip()
    if env_val and not env_val.startswith("your_"):
        return env_val

    try:
        secret_val = str(st.secrets.get(key_name, "")).strip()
        if secret_val and not secret_val.startswith("your_"):
            return secret_val
    except Exception:
        pass

    return ""


def build_documents() -> list[Document]:
    """Convert hardcoded 3-page policy into LangChain Documents."""
    return [
        Document(
            page_content=item["content"],
            metadata={
                "source": POLICY_TITLE,
                "page": item["page"],
                "section": item["section"],
            },
        )
        for item in POLICY_PAGES
    ]


@st.cache_resource(show_spinner="Indexing 3-page Term Insurance policy into FAISS...")
def get_vectorstore_and_chunks(openai_api_key: str):
    """Chunk the 3-page policy and build the FAISS index (cached per key hash)."""
    raw_docs = build_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, chunks


def format_context(docs: list[Document]) -> str:
    """Format retrieved chunks with page and section citations."""
    formatted = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "?")
        section = doc.metadata.get("section", "Policy")
        formatted.append(f"[Excerpt {i} | Page {page} — {section}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def ask_rag(question: str, vectorstore: FAISS, deepseek_api_key: str, top_k: int = 4):
    """Retrieve top-k chunks from FAISS and generate a grounded answer via deepseek-chat."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(question)
    context_text = format_context(retrieved_docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", RAG_HUMAN_PROMPT),
        ]
    )
    llm = ChatDeepSeek(
        model=LLM_MODEL,
        api_key=deepseek_api_key,
        temperature=0.0,
        max_tokens=700,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question})
    return answer.strip(), retrieved_docs


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Term Insurance RAG Assistant",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Term Insurance RAG Chatbot")
st.caption(
    f"Domain: **Insurance → Term Insurance** | Embeddings: `{EMBEDDING_MODEL}` (OpenAI) | "
    f"Vector DB: **FAISS** | LLM: `{LLM_MODEL}` (DeepSeek)"
)

with st.sidebar:
    st.header("⚙️ Configuration")

    openai_key = get_secret("OPENAI_API_KEY")
    deepseek_key = get_secret("DEEPSEEK_API_KEY")

    st.subheader("API Keys Status")
    st.write(f"OpenAI (`{EMBEDDING_MODEL}`): {'✅ Ready' if openai_key else '❌ Missing'}")
    st.write(f"DeepSeek (`{LLM_MODEL}`): {'✅ Ready' if deepseek_key else '❌ Missing'}")

    if not openai_key or not deepseek_key:
        with st.expander("Enter API Keys Manually (Session Only)", expanded=True):
            if not openai_key:
                st.text_input(
                    "OPENAI_API_KEY",
                    type="password",
                    key="manual_OPENAI_API_KEY",
                    help="Used only for OpenAI text-embedding-3-small embeddings.",
                )
            if not deepseek_key:
                st.text_input(
                    "DEEPSEEK_API_KEY",
                    type="password",
                    key="manual_DEEPSEEK_API_KEY",
                    help="Used for DeepSeek deepseek-chat responses.",
                )
        openai_key = get_secret("OPENAI_API_KEY")
        deepseek_key = get_secret("DEEPSEEK_API_KEY")

    st.divider()
    top_k = st.slider(
        "Retrieved Chunks (k)",
        min_value=2,
        max_value=6,
        value=4,
        help="Number of FAISS chunks passed to DeepSeek as grounding context.",
    )

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("💡 Try Sample Questions")
    for idx, sample_q in enumerate(SUGGESTED_QUESTIONS):
        if st.button(sample_q, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_question = sample_q

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

tab_chat, tab_doc = st.tabs(["💬 Ask the Policy Chatbot", "📄 View 3-Page Policy Document"])

with tab_doc:
    st.subheader(POLICY_TITLE)
    st.info(
        "Use this viewer to inspect the exact 3-page hardcoded Term Insurance policy text "
        "indexed in FAISS and verify whether every chatbot answer is strictly grounded."
    )

    view_mode = st.radio(
        "Display Mode",
        options=["All 3 Pages", "Page by Page", "Inspect FAISS Chunks"],
        horizontal=True,
    )

    if view_mode == "All 3 Pages":
        for page_data in POLICY_PAGES:
            with st.expander(
                f"Page {page_data['page']}: {page_data['section']}", expanded=True
            ):
                st.text(page_data["content"])

    elif view_mode == "Page by Page":
        selected_page = st.selectbox(
            "Select Page",
            options=[p["page"] for p in POLICY_PAGES],
            format_func=lambda num: f"Page {num}: {POLICY_PAGES[num - 1]['section']}",
        )
        page_data = POLICY_PAGES[selected_page - 1]
        st.markdown(f"### Page {page_data['page']}: {page_data['section']}")
        st.text(page_data["content"])

    else:
        if openai_key:
            try:
                _, chunks = get_vectorstore_and_chunks(openai_key)
                st.write(f"Total indexed FAISS chunks: **{len(chunks)}**")
                for i, ch in enumerate(chunks, start=1):
                    with st.expander(
                        f"Chunk {i} — Page {ch.metadata['page']} ({ch.metadata['section']})"
                    ):
                        st.text(ch.page_content)
            except Exception as exc:
                st.error(f"Could not index chunks with OpenAI embeddings: {exc}")
        else:
            st.warning("Provide `OPENAI_API_KEY` to inspect the indexed FAISS chunks.")

with tab_chat:
    if not openai_key or not deepseek_key:
        st.warning(
            "Both `OPENAI_API_KEY` (for `text-embedding-3-small`) and `DEEPSEEK_API_KEY` "
            "(for `deepseek-chat`) are required. Add them in `.env` locally, in Streamlit "
            "Cloud Secrets, or in the sidebar."
        )
        st.stop()

    try:
        vectorstore, chunks = get_vectorstore_and_chunks(openai_key)
    except Exception as exc:
        st.error(f"Failed to build FAISS index with OpenAI `{EMBEDDING_MODEL}`: {exc}")
        st.stop()
    st.success(
        f"FAISS index ready: **3 pages** split into **{len(chunks)} chunks** "
        f"using `{EMBEDDING_MODEL}`."
    )

    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("🔍 Verify Grounding — Retrieved Policy Excerpts"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        st.markdown(
                            f"**Excerpt {idx} — Page {src['page']}** (`{src['section']}`)"
                        )
                        st.text(src["content"])

    # Accept input from either chat_input or sidebar sample button
    user_input = st.chat_input("Ask any question about HorizonGuard Term Life Shield...")
    pending = st.session_state.pop("pending_question", None)
    prompt_text = user_input or pending

    if prompt_text:
        st.session_state.messages.append({"role": "user", "content": prompt_text})
        with st.chat_message("user"):
            st.markdown(prompt_text)

        with st.chat_message("assistant"):
            with st.spinner("Searching FAISS and generating grounded answer with DeepSeek..."):
                try:
                    answer_text, docs = ask_rag(
                        question=prompt_text,
                        vectorstore=vectorstore,
                        deepseek_api_key=deepseek_key,
                        top_k=top_k,
                    )
                except Exception as exc:
                    answer_text = f"Error generating response: {exc}"
                    docs = []

            st.markdown(answer_text)
            sources_payload = [
                {
                    "page": d.metadata.get("page", "?"),
                    "section": d.metadata.get("section", "Policy"),
                    "content": d.page_content,
                }
                for d in docs
            ]
            if sources_payload:
                with st.expander("🔍 Verify Grounding — Retrieved Policy Excerpts"):
                    for idx, src in enumerate(sources_payload, start=1):
                        st.markdown(
                            f"**Excerpt {idx} — Page {src['page']}** (`{src['section']}`)"
                        )
                        st.text(src["content"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer_text,
                "sources": sources_payload,
            }
        )
