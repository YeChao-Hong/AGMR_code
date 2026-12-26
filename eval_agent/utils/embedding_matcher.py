import torch
import numpy as np
from typing import List, Optional
from transformers import AutoTokenizer, AutoModel
import logging
import os
import pickle

logger = logging.getLogger("agent_frame")


class EmbeddingMatcher:
    """
    Embedding-based task matcher using embedding model with caching support.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-8B", device: Optional[str] = None):
        """
        Initialize the embedding matcher.

        Args:
            model_name: HuggingFace model name for embeddings
            device: Device to run the model on (cuda/cpu). Auto-detected if None.
        """
        self.model_name = model_name

        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Loading embedding model: {model_name} on {self.device}")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Successfully loaded embedding model")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

        # Cache for pre-computed embeddings
        self.cached_embeddings = None
        self.cached_texts = None

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode texts into embeddings.

        Args:
            texts: List of text strings to encode
            batch_size: Batch size for encoding

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]

                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                )

                # Move to device
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Get embeddings
                outputs = self.model(**inputs)

                # Use mean pooling over token embeddings
                embeddings = self.mean_pooling(outputs, inputs['attention_mask'])

                # Normalize embeddings
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

                all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings)

    def mean_pooling(self, model_output, attention_mask):
        """
        Perform mean pooling on token embeddings.

        Args:
            model_output: Model output containing last_hidden_state
            attention_mask: Attention mask for valid tokens

        Returns:
            Pooled embeddings
        """
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask

    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score (0 to 1)
        """
        # Cosine similarity (embeddings are already normalized)
        similarity = np.dot(embedding1, embedding2)
        # Convert from [-1, 1] to [0, 1]
        return (similarity + 1) / 2

    def precompute_embeddings(self, texts: List[str], cache_path: Optional[str] = None):
        """
        Pre-compute embeddings for a list of texts and optionally cache them.

        Args:
            texts: List of texts to encode
            cache_path: Optional path to save/load cached embeddings
        """
        # Try to load from cache first
        if cache_path and os.path.exists(cache_path):
            logger.info(f"Loading pre-computed embeddings from cache: {cache_path}")
            try:
                with open(cache_path, 'rb') as f:
                    cache_data = pickle.load(f)
                    self.cached_embeddings = cache_data['embeddings']
                    self.cached_texts = cache_data['texts']

                    # Verify cache matches current texts
                    if self.cached_texts == texts:
                        logger.info(f"Successfully loaded {len(texts)} cached embeddings")
                        return
                    else:
                        logger.warning("Cached embeddings don't match current texts, recomputing...")
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}, recomputing...")

        # Compute embeddings
        logger.info(f"Computing embeddings for {len(texts)} texts...")
        self.cached_embeddings = self.encode(texts)
        self.cached_texts = texts
        logger.info(f"Finished computing embeddings")

        # Save to cache if path provided
        if cache_path:
            try:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                with open(cache_path, 'wb') as f:
                    pickle.dump({
                        'embeddings': self.cached_embeddings,
                        'texts': self.cached_texts
                    }, f)
                logger.info(f"Saved embeddings to cache: {cache_path}")
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")

    def find_most_similar(
        self,
        query_text: str,
        candidate_texts: List[str],
        threshold: float = 0.5
    ) -> tuple[Optional[int], Optional[float]]:
        """
        Find the most similar text from candidates.

        Args:
            query_text: Query text to match
            candidate_texts: List of candidate texts
            threshold: Minimum similarity threshold

        Returns:
            Tuple of (best_index, best_similarity) or (None, None) if no match
        """
        if not candidate_texts:
            return None, None

        # Encode query
        query_embedding = self.encode([query_text])[0]

        # Use cached embeddings if available and matching
        if self.cached_embeddings is not None and self.cached_texts == candidate_texts:
            candidate_embeddings = self.cached_embeddings
        else:
            # Encode candidates
            candidate_embeddings = self.encode(candidate_texts)

        # Compute similarities using vectorized operations
        similarities = np.array([
            self.compute_similarity(query_embedding, candidate_emb)
            for candidate_emb in candidate_embeddings
        ])

        # Find best match
        best_idx = np.argmax(similarities)
        best_similarity = similarities[best_idx]

        if best_similarity >= threshold:
            return best_idx, best_similarity
        else:
            return None, None


# Global singleton instance
_embedding_matcher_instance = None


def get_embedding_matcher(model_name: str = "Qwen/Qwen3-Embedding-8B", device: Optional[str] = None) -> EmbeddingMatcher:
    """
    Get or create a singleton embedding matcher instance.

    Args:
        model_name: HuggingFace model name for embeddings
        device: Device to run the model on

    Returns:
        EmbeddingMatcher instance
    """
    global _embedding_matcher_instance

    if _embedding_matcher_instance is None:
        _embedding_matcher_instance = EmbeddingMatcher(model_name=model_name, device=device)

    return _embedding_matcher_instance
