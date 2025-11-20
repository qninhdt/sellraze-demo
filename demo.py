import streamlit as st
import json
import os
import numpy as np
from PIL import Image
import io
import base64
import chromadb
from dotenv import load_dotenv
import torch
from transformers import AutoModel, AutoProcessor

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# --- CONFIGURATION ---
load_dotenv()

CATEGORIES_PATH = "categories.json"
PRODUCTS_PATH = "products.json"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "product_embeddings"

# Local HuggingFace Model IDs
HF_MODEL_ID = "google/siglip2-large-patch16-512"
HF_PROCESSOR_ID = os.getenv("HF_PROCESSOR_ID", HF_MODEL_ID)
SIGLIP_TEXT_MAX_LENGTH = 64

# OpenRouter Config
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# Check for CUDA
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- SYSTEM INITIALIZATION ---


@st.cache_resource
def load_local_clip_model():
    """
    Loads the SigLIP model locally onto the GPU (if available).
    """
    print(f"Loading SigLIP model ({HF_MODEL_ID}) to {DEVICE}...")
    model_kwargs = {}
    if DEVICE == "cuda":
        model_kwargs["attn_implementation"] = "sdpa"
    model = AutoModel.from_pretrained(HF_MODEL_ID, **model_kwargs).to(DEVICE)
    processor = AutoProcessor.from_pretrained(HF_PROCESSOR_ID, use_fast=True)
    return model, processor


def ensure_rgb(image: Image.Image) -> Image.Image:
    """
    Guarantees the incoming PIL image has three RGB channels.
    """
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def get_chroma_collection():
    """
    Initializes Local Vector DB (ChromaDB).
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    return collection


# --- CORE FUNCTIONS ---


def get_image_embedding(model, processor, image):
    """
    Generates vector embedding for a single image using local GPU.
    """
    image = ensure_rgb(image)
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(DEVICE)
    with torch.no_grad():
        image_features = model.get_image_features(pixel_values=pixel_values)
    # Normalize
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features.cpu().numpy()[0]


def format_siglip_prompt(prompt):
    """
    Normalizes category prompts for the SigLIP text template.
    """
    text = (prompt or "").strip()
    prefix = "a photo of"
    if text.lower().startswith(prefix):
        text = text[len(prefix) :].strip()
    if not text:
        text = "a product"
    return f"This is a photo of {text}."


def classify_category(model, processor, image, schema):
    """
    Classifies image into a category using SigLIP zero-shot probabilities.
    """
    categories = schema["categories"]
    cat_names = list(categories.keys())
    prompts = [
        format_siglip_prompt(data["classification_prompt"])
        for _, data in categories.items()
    ]

    safe_image = ensure_rgb(image)
    inputs = processor(
        text=prompts,
        images=safe_image,
        padding="max_length",
        max_length=SIGLIP_TEXT_MAX_LENGTH,
        return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits_per_image = outputs.logits_per_image[0]
    probs = torch.sigmoid(logits_per_image).cpu().numpy()
    best_idx = int(np.argmax(probs))

    image_features = outputs.image_embeds[0]
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

    return cat_names[best_idx], float(probs[best_idx]), image_features.cpu().numpy()


def extract_metadata(image, category, schema_data):
    """
    Uses vLLM (Gemini via OpenRouter) to extract metadata strictly following schema.
    """
    if not OPENROUTER_API_KEY:
        return {"error": "Missing OpenRouter Key"}

    # Load attributes config
    common = schema_data["common_attributes"]
    specific = schema_data["categories"][category]["specific_attributes"]
    target_attributes = common + specific

    # Convert Image to Base64
    buffered = io.BytesIO()
    image = ensure_rgb(image)
    image.save(buffered, format="JPEG")
    b64_img = base64.b64encode(buffered.getvalue()).decode("utf-8")

    prompt = f"""
    You are an AI Scanner. 
    Image Category: '{category}'.
    Task: Extract values for these exact keys: {json.dumps(target_attributes)}.
    Output JSON only. Use null if not visible.
    """

    llm = ChatOpenAI(
        model="google/gemini-2.5-flash",
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )

    msg = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
            },
        ]
    )

    try:
        res = llm.invoke([msg])
        content = res.content.replace("```json", "").replace("```", "").strip()
        return json.loads(content)
    except Exception as e:
        st.error(f"Extraction Error: {e}")
        return {}


# --- SEARCH MODES ---


def search_by_vector(collection, img_vec, top_k=5, category=None):
    """
    Mode 1: Vector Only Search (ChromaDB).
    """
    results = collection.query(query_embeddings=[img_vec.tolist()], n_results=top_k)

    candidates = []
    if results["ids"]:
        ids = results["ids"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for i, pid in enumerate(ids):
            meta = metadatas[i]
            if category and meta.get("category") != category:
                continue
            candidates.append(
                {
                    "id": pid,
                    "similarity": 1 - distances[i],  # Cosine distance to similarity
                    "attributes": meta,
                }
            )
    return candidates


def search_by_metadata(all_products, extracted_meta, category=None):
    """
    Mode 2: Metadata Only Search (Soft Match).
    """
    ranked = []
    for item in all_products:
        if category and item.get("category") != category:
            continue
        score = calculate_match_score(item["attributes"], extracted_meta)
        if score > 0:
            item["match_score"] = score
            ranked.append(item)

    return sorted(ranked, key=lambda x: x["match_score"], reverse=True)[:10]


def search_hybrid(collection, all_products, img_vec, extracted_meta, category=None):
    """
    Mode 3: Hybrid Search (Vector Retrieval + Metadata Re-ranking).
    """
    # 1. Retrieve broad candidates (Top 20)
    vector_candidates = search_by_vector(
        collection, img_vec, top_k=20, category=category
    )

    ranked = []
    for cand in vector_candidates:
        # Retrieve full object details
        original_item = next((p for p in all_products if p["id"] == cand["id"]), None)
        if original_item:
            visual_score = cand["similarity"]
            meta_score = calculate_match_score(
                original_item["attributes"], extracted_meta
            )

            # Hybrid Formula: 60% Visual + 40% Metadata
            final_score = (visual_score * 0.6) + (meta_score * 0.4)

            original_item["final_score"] = final_score
            original_item["visual_score"] = visual_score
            original_item["meta_match_score"] = meta_score
            ranked.append(original_item)

    return sorted(ranked, key=lambda x: x["final_score"], reverse=True)[:5]


def calculate_match_score(db_attrs, query_attrs):
    matches = 0
    valid_keys = 0

    for k, v in query_attrs.items():
        if v:
            valid_keys += 1
            db_v = db_attrs.get(k)
            if db_v and str(v).lower() in str(db_v).lower():
                matches += 1

    return matches / valid_keys if valid_keys > 0 else 0


# --- DB SYNC ---


def sync_db_to_chroma(model, processor, collection, products):
    """
    Indexes products.json into local ChromaDB using local GPU model.
    """
    if collection.count() == 0:
        with st.spinner(f"⚡ Indexing Database on {DEVICE}..."):
            ids = []
            embeddings = []
            metadatas = []

            for p in products:
                if os.path.exists("./images/" + p["image_path"]):
                    try:
                        img = ensure_rgb(Image.open("./images/" + p["image_path"]))
                        vec = get_image_embedding(model, processor, img)

                        ids.append(p["id"])
                        embeddings.append(vec.tolist())

                        # Flatten metadata for Chroma
                        safe_meta = {k: str(v) for k, v in p["attributes"].items()}
                        safe_meta.update(
                            {
                                "name": p["name"],
                                "image_path": p["image_path"],
                                "price": str(p["price"]),
                                "category": p["category"],
                            }
                        )
                        metadatas.append(safe_meta)
                    except Exception as e:
                        print(f"Skipping {p['name']}: {e}")

            if ids:
                collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas)
        st.success(f"Indexed {len(ids)} products to ChromaDB!")


# --- MAIN UI ---

st.set_page_config(layout="wide", page_title="Sellraze Demo")
st.title(f"🛍️ Sellraze Demo")

# Load Local Model
clip_model, clip_processor = load_local_clip_model()
chroma_col = get_chroma_collection()

# Load JSON Data
with open(CATEGORIES_PATH) as f:
    schema = json.load(f)
with open(PRODUCTS_PATH) as f:
    products_db = json.load(f)

# Auto Index
sync_db_to_chroma(clip_model, clip_processor, chroma_col, products_db)

# Sidebar
with st.sidebar:
    st.header("Search Configuration")
    search_mode = st.radio(
        "Select Search Mode:",
        ("Vector Only", "Metadata Only", "Hybrid (Vector + Metadata)"),
    )
    st.success(f"Mode: {search_mode}")

# Layout
col_left, col_right = st.columns([1, 2])

with col_left:
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])
    if uploaded_file:
        input_img = Image.open(uploaded_file)
        st.image(input_img, caption="Query Image", width="stretch")

        if st.button("🔍 EXECUTE SEARCH", type="primary"):
            st.divider()

            results = []
            meta_extracted = {}

            with st.status("Running Local Pipeline...") as status:

                # 1. Classify
                status.write("🧠 Classifying & Embedding...")
                cat, conf, img_vec = classify_category(
                    clip_model, clip_processor, input_img, schema
                )
                st.write(f"Detected: **{cat}** ({conf:.2f})")

                # 2. Search Logic
                if search_mode == "Vector Only":
                    status.write("⚡ Querying Vector DB...")
                    raw_results = search_by_vector(chroma_col, img_vec, category=cat)
                    results = []
                    for r in raw_results:
                        r_disp = r["attributes"]
                        r_disp["visual_score"] = r["similarity"]
                        results.append(r_disp)

                elif search_mode == "Metadata Only":
                    status.write("📝 Extracting Metadata (vLLM)...")
                    meta_extracted = extract_metadata(input_img, cat, schema)
                    st.json(meta_extracted, expanded=False)

                    status.write("🔎 Scanning Database...")
                    results = search_by_metadata(
                        products_db, meta_extracted, category=cat
                    )

                elif search_mode == "Hybrid (Vector + Metadata)":
                    status.write("📝 Extracting Metadata (vLLM)...")
                    meta_extracted = extract_metadata(input_img, cat, schema)
                    st.json(meta_extracted, expanded=False)

                    status.write("⚖️ Hybrid Re-ranking...")
                    results = search_hybrid(
                        chroma_col,
                        products_db,
                        img_vec,
                        meta_extracted,
                        category=cat,
                    )

                status.update(label="Done", state="complete")

            st.session_state["results"] = results
            st.session_state["mode"] = search_mode

with col_right:
    st.subheader("Results")

    if "results" in st.session_state:
        res = st.session_state["results"]
        mode = st.session_state["mode"]

        if not res:
            st.warning("No products found.")

        for item in res:
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                with c1:
                    img_path = item.get("image_path")
                    if img_path and os.path.exists("./images/" + img_path):
                        st.image("./images/" + img_path)
                    else:
                        st.error("Image not found")

                with c2:
                    st.subheader(item.get("name", "Unknown"))
                    st.write(
                        f"**Category:** {item.get('category')} | **Price:** ${item.get('price')}"
                    )

                    col_metric = st.columns(3)
                    if mode == "Vector Only":
                        col_metric[0].metric(
                            "Visual Score", f"{item.get('visual_score', 0):.1%}"
                        )
                    elif mode == "Metadata Only":
                        col_metric[0].metric(
                            "Attr Match", f"{item.get('match_score', 0):.1%}"
                        )
                    else:
                        col_metric[0].metric(
                            "Hybrid Score", f"{item.get('final_score', 0):.1%}"
                        )
                        col_metric[1].metric(
                            "Visual", f"{item.get('visual_score', 0):.1%}"
                        )
                        col_metric[2].metric(
                            "Meta", f"{item.get('meta_match_score', 0):.1%}"
                        )

                    with st.expander("Details"):
                        if "attributes" in item and isinstance(
                            item["attributes"], dict
                        ):
                            st.json(item["attributes"])
                        else:
                            st.json(
                                {
                                    k: v
                                    for k, v in item.items()
                                    if k not in ["image_path", "visual_score"]
                                }
                            )
