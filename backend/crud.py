from sqlalchemy.orm import Session
from database import Complaint
from schemas import ComplaintCreate
from typing import List, Optional
from datetime import datetime

def create_complaint(db: Session, complaint: ComplaintCreate) -> Complaint:
    """Create a new complaint in the database"""
    db_complaint = Complaint(
        type=complaint.type,
        image_url=complaint.image_url,
        location=complaint.location,
        district=complaint.district,
        description=complaint.description,
        confidence=complaint.confidence,
        status="registered"
    )
    db.add(db_complaint)
    db.commit()
    db.refresh(db_complaint)
    return db_complaint

def get_complaint(db: Session, complaint_id: int) -> Optional[Complaint]:
    """Get a complaint by ID"""
    return db.query(Complaint).filter(Complaint.id == complaint_id).first()

def get_complaints(
    db: Session,
    skip: int = 0,
    limit: int = 100,
    type: Optional[str] = None,
    status: Optional[str] = None,
    district: Optional[str] = None
) -> List[Complaint]:
    """Get complaints with optional filters"""
    query = db.query(Complaint)
    
    if type:
        query = query.filter(Complaint.type == type)
    if status:
        query = query.filter(Complaint.status == status)
    if district:
        query = query.filter(Complaint.district == district)
    
    return query.offset(skip).limit(limit).all()

def update_complaint_status(db: Session, complaint_id: int, status: str) -> Optional[Complaint]:
    """Update complaint status"""
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if complaint:
        complaint.status = status
        complaint.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(complaint)
    return complaint

def upvote_complaint(db: Session, complaint_id: int) -> Optional[Complaint]:
    """Increment upvotes for a complaint"""
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if complaint:
        complaint.upvotes += 1
        complaint.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(complaint)
    return complaint

def get_complaints_by_district(db: Session, district: str) -> List[Complaint]:
    """Get all complaints for a specific district"""
    return db.query(Complaint).filter(Complaint.district == district).all()

def get_complaint_stats(db: Session) -> dict:
    """Get complaint statistics"""
    total = db.query(Complaint).count()
    registered = db.query(Complaint).filter(Complaint.status == "registered").count()
    in_progress = db.query(Complaint).filter(Complaint.status == "in_progress").count()
    resolved = db.query(Complaint).filter(Complaint.status == "resolved").count()
    
    return {
        "total": total,
        "registered": registered,
        "in_progress": in_progress,
        "resolved": resolved
    }
