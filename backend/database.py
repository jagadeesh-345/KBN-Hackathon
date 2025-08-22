from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

# SQLite database URL
SQLITE_DATABASE_URL = "sqlite:///./civic_reporter.db"

# Create engine
engine = create_engine(
    SQLITE_DATABASE_URL, connect_args={"check_same_thread": False}
)

# Create SessionLocal class
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create Base class
Base = declarative_base()

class Complaint(Base):
    """Complaint model for database"""
    __tablename__ = "complaints"
    
    id = Column(Integer, primary_key=True, index=True)
    type = Column(String, index=True)  # pothole, garbage, etc.
    image_url = Column(String)  # path to uploaded image
    location = Column(String)  # address or coordinates
    district = Column(String, index=True)  # for filtering
    status = Column(String, default="registered", index=True)  # registered, in_progress, resolved
    confidence = Column(Float)  # AI model confidence
    description = Column(String)  # optional user description
    upvotes = Column(Integer, default=0)  # community engagement
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

def init_db():
    """Initialize database tables"""
    Base.metadata.create_all(bind=engine)
    print("Database initialized successfully")

def get_db():
    """Dependency to get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
