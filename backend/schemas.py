from pydantic import BaseModel
from datetime import datetime
from typing import Optional, Dict

class ComplaintBase(BaseModel):
    """Base complaint schema"""
    type: str
    image_url: Optional[str] = None
    location: str
    district: Optional[str] = None
    description: Optional[str] = None
    confidence: Optional[float] = None

class ComplaintCreate(ComplaintBase):
    """Schema for creating a complaint"""
    pass

class ComplaintUpdate(BaseModel):
    """Schema for updating complaint status"""
    status: str  # registered, in_progress, resolved

class ComplaintResponse(ComplaintBase):
    """Schema for complaint response"""
    id: int
    status: str
    upvotes: int
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True

class PredictionResponse(BaseModel):
    """Schema for AI prediction response"""
    label: str
    confidence: float
    all_predictions: Dict[str, float]

class UpvoteRequest(BaseModel):
    """Schema for upvoting a complaint"""
    complaint_id: int
