"""
skills/rag_retriever.py
Builds and queries the ChromaDB vector store of robot skills.
Run build_index() once at startup; query_skills() at every planning call.
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from skills.skill_library import SKILLS, get_skill_document


CHROMA_PATH = "./data/skill_store"
COLLECTION_NAME = "robot_skills"
EMBED_MODEL = "all-MiniLM-L6-v2"


class SkillRetriever:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL)
        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def build_index(self, force_rebuild: bool = False):
        """Embed all skills and store in ChromaDB. Safe to call multiple times."""
        existing = self.collection.get()
        if existing["ids"] and not force_rebuild:
            print(f"[RAG] Skill index already contains {len(existing['ids'])} skills. Skipping rebuild.")
            return

        print("[RAG] Building skill index...")
        ids, documents, embeddings, metadatas = [], [], [], []

        for skill in SKILLS:
            doc = get_skill_document(skill)
            emb = self.model.encode(doc).tolist()
            ids.append(skill["id"])
            documents.append(doc)
            embeddings.append(emb)
            metadatas.append({
                "category": skill["category"],
                "skill_id": skill["id"],
                "example": skill["example"]
            })

        # Upsert so rebuilds don't duplicate
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"[RAG] Indexed {len(ids)} skills into ChromaDB.")

    def query_skills(
        self,
        goal: str,
        scene_description: str = "",
        top_k: int = 4,
        category_filter: str | None = None
    ) -> list[dict]:
        """
        Retrieve top-k relevant skills for a given goal + scene context.
        Returns list of skill dicts with id, document, score, and metadata.
        """
        query_text = f"{goal}. Scene: {scene_description}" if scene_description else goal
        query_embedding = self.model.encode(query_text).tolist()

        where = {"category": category_filter} if category_filter else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        skills_retrieved = []
        for i, skill_id in enumerate(results["ids"][0]):
            skills_retrieved.append({
                "id": skill_id,
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": round(1 - results["distances"][0][i], 3)  # cosine similarity
            })

        print(f"[RAG] Retrieved {len(skills_retrieved)} skills for goal: '{goal}'")
        for s in skills_retrieved:
            print(f"       {s['id']} (score={s['score']})")

        return skills_retrieved

    def format_for_prompt(self, skills: list[dict]) -> str:
        """Format retrieved skills as a clean block for LLM prompt injection."""
        lines = ["Available robot skills (use ONLY these):"]
        for s in skills:
            lines.append(f"\n--- {s['id'].upper()} ---")
            lines.append(s["document"])
        return "\n".join(lines)