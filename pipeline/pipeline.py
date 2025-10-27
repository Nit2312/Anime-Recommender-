from src.vector_store import VectorStoreBuilder
from src.recommender import AnimeRecommender
from config.config import GROQ_API_KEY, MODEL_NAME
from utils.logger import get_logger
from utils.custom_exception import CustomException
from src.vector_store import VectorStoreBuilder

logger = get_logger(__name__)

class AnimeRecommendationPipeline:
    def __init__(self, persist_dir="chroma_db"):
        try:
            logger.info("Initializing Recommendation Pipeline")
            
            vector_build = VectorStoreBuilder(csv_path="", presistent_dir=persist_dir)
            
            retriever = vector_build.load_vectorstore().as_retriever()
            
            self.recommender = AnimeRecommender(retriever, GROQ_API_KEY, MODEL_NAME)
            
            logger.info("Pipeline initialized successfully")
            
            
        except Exception as e:
            logger.error(f"Error initializing pipeline: {e}")
            raise CustomException(f"Failed to initialize pipeline: {e}")
            
        
    def recommend(self, query: str)->str:
        try:
            logger.info(f"Generating recommendation for query: {query}")
            recommendation = self.recommender.get_recommendation(query)
            logger.info("Recommendation generated successfully")
            return recommendation
        except Exception as e:
            logger.error(f"Error generating recommendation: {e}")
            raise CustomException(f"Failed to generate recommendation: {e}")