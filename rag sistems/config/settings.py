"""
تنظیمات سیستم RAG
"""
import os
from typing import List, Optional


class Settings:
    """تنظیمات اصلی سیستم"""
    
    def __init__(self):
        # API Keys - مستقیماً در کد قرار داده شده
        self.gemini_api_keys = [
    "AIzaSyAqOekbRPzY2lja5ORcTBhV3LyWFWHCjIM",
    "AIzaSyBdimyGBCumHkrS1LdHcz04LJGQI0XVgck",
    "AIzaSyCsKJL-EnK-JgHKfxabfIEc8c3DD4WZAmo",  
    "AIzaSyDbYXNFRKdtm6ynticrqIXJGNJhH2FVbbk",  
    "AIzaSyA0xFVN6jq8snL-ctVSPgnnEdXHTbrEoqM",
    "AIzaSyAwAhqQQ9olmSgI7T2eWjTnXAOxJkIoSrQ",
    "AIzaSyCV6lOoMmn6wSPvs3TXDFgDWGtiST3nzfM",
    "AIzaSyARijRqs7rrY4pAfMBa1HCiIEO68YqQLOs",
    "AIzaSyAVQxd_5aih6Qw8vhTV6NLjeQm58h4xMzE",
    "AIzaSyBbLYkQTkVcs8r0ShSPQeuqorXPb1LTs3A",
    "AIzaSyB_y88E1nraoabSsPzsBW089XuIpgFqIUo",
    "AIzaSyBppXrQPVa8yHGmbaeiT8zshp0LtsThCOA",
    "AIzaSyBNoizo9_hT-cVLKXMJc4Xf7e3Chdblc3o",
    "AIzaSyCzi1gOqooTqnCNKmrgY-zwaC6HcH1lQRw",
    "AIzaSyChVHy3xuSE4M6XPfDbJqQ-FI4pfXNYyWc",
    "AIzaSyBkaaitsh5D43rCEgR53IHxOYC6oz8VhI8",
    "AIzaSyCQKKI8Nq5QlI-nGfevH6yuS2Y6OlmjGq8"
]
        
        self.gemini_api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
        
        # استفاده از اولین کلید به عنوان پیش‌فرض
        self.gemini_api_key = self.gemini_api_keys[0]
        
        self.openai_api_key = None
        self.anthropic_api_key = None
    
        # Database Configuration
        self.chroma_db_path = "./data/chroma_db"
        self.vector_dimension = 768
        
        # Processing Configuration
        self.chunk_size = 1000
        self.chunk_overlap = 200
        self.max_chunks_per_document = 1000
        
        # LLM Configuration
        self.default_llm_model = "gemini-pro"
        self.temperature = 0.7
        self.max_tokens = 2048
        
        # Logging Configuration
        self.log_level = "INFO"
        self.log_file_path = "./logs/rag_system.log"
        
        # File Processing
        self.supported_extensions = [".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".epub", ".mobi", ".xlsx", ".xls", ".csv", ".pptx", ".ppt", ".html", ".htm", ".xml", ".json"]
        self.max_file_size_mb = 50
        
        # Performance
        self.batch_size = 10
        self.max_concurrent_processes = 4
        
        # Paths
        self.input_dir = "./data/input"
        self.processed_dir = "./data/processed"
        self.output_dir = "./data/output"
    
# ایجاد نمونه تنظیمات
settings = Settings()

# ایجاد پوشه‌های مورد نیاز
os.makedirs(settings.input_dir, exist_ok=True)
os.makedirs(settings.processed_dir, exist_ok=True)
os.makedirs(settings.output_dir, exist_ok=True)
os.makedirs(os.path.dirname(settings.log_file_path), exist_ok=True)
os.makedirs(settings.chroma_db_path, exist_ok=True)
