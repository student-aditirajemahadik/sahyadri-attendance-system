from datetime import datetime

from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    ForeignKey,
    Text,
    UniqueConstraint,
    LargeBinary,
)
from sqlalchemy.orm import relationship

from database import Base


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    roll_number = Column(String(50), unique=True, index=True, nullable=False)
    name = Column(String(100), nullable=False)
    department = Column(String(100), nullable=False, default="Computer Engineering")
    year = Column(String(20), nullable=False, default="1st Year")
    student_email = Column(String(150), nullable=True)
    parent_email = Column(String(150), nullable=True)

    # Retained for compatibility with existing SQLite databases.
    # New face features are stored in the face_embeddings table.
    face_data_path = Column(String(255), nullable=True)

    created_at = Column(DateTime, default=datetime.now)

    attendance_records = relationship(
        "Attendance",
        back_populates="student",
        cascade="all, delete-orphan",
    )

    face_embedding = relationship(
        "FaceEmbedding",
        back_populates="student",
        uselist=False,
        cascade="all, delete-orphan",
    )

    def to_dict(self):
        has_face = self.face_embedding is not None
        return {
            "id": self.id,
            "roll_number": self.roll_number,
            "name": self.name,
            "department": self.department,
            "year": self.year,
            "student_email": self.student_email or "",
            "parent_email": self.parent_email or "",
            "face_data_path": None,
            "has_face": has_face,
            "created_at": (
                self.created_at.strftime("%Y-%m-%d %H:%M:%S")
                if self.created_at else None
            ),
        }


class FaceEmbedding(Base):
    """
    Stores numerical face-recognition features in the database.

    One record per student. The binary data contains serialized
    NumPy embedding arrays, not original student photographs.
    """

    __tablename__ = "face_embeddings"

    student_id = Column(
        Integer,
        ForeignKey("students.id", ondelete="CASCADE"),
        primary_key=True,
    )

    embedding_data = Column(LargeBinary, nullable=False)

    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    student = relationship(
        "Student",
        back_populates="face_embedding",
    )


class Attendance(Base):
    __tablename__ = "attendance"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    student_id = Column(
        Integer,
        ForeignKey("students.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    student_name = Column(String(100), nullable=True)
    roll_number = Column(String(50), nullable=True)
    department = Column(String(100), nullable=True)
    year = Column(String(20), nullable=True)
    date = Column(String(10), nullable=False, index=True)
    time = Column(String(10), nullable=False)
    status = Column(String(20), default="Present")
    email_status = Column(String(150), default="Pending")
    created_at = Column(DateTime, default=datetime.now)

    student = relationship(
        "Student",
        back_populates="attendance_records",
    )

    email_logs = relationship(
        "EmailLog",
        back_populates="attendance",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        UniqueConstraint(
            "student_id",
            "date",
            name="uq_student_date_attendance",
        ),
    )

    def to_dict(self):
        s_name = (
            self.student.name
            if self.student
            else (self.student_name or "Unknown")
        )
        s_roll = (
            self.student.roll_number
            if self.student
            else (self.roll_number or "N/A")
        )
        s_dept = (
            self.student.department
            if self.student
            else (self.department or "N/A")
        )
        s_year = (
            self.student.year
            if self.student
            else (self.year or "N/A")
        )

        return {
            "id": self.id,
            "student_id": self.student_id,
            "student_name": s_name,
            "roll_number": s_roll,
            "department": s_dept,
            "year": s_year,
            "date": self.date,
            "time": self.time,
            "status": self.status,
            "email_status": self.email_status or "Pending",
            "created_at": (
                self.created_at.strftime("%Y-%m-%d %H:%M:%S")
                if self.created_at else None
            ),
        }


class EmailLog(Base):
    __tablename__ = "email_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    attendance_id = Column(
        Integer,
        ForeignKey("attendance.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    recipient_email = Column(String(150), nullable=False)
    email_type = Column(String(50), default="STUDENT")
    status = Column(String(20), nullable=False, default="NOT_SENT")
    sent_at = Column(DateTime, default=datetime.now)
    error_message = Column(Text, nullable=True)

    attendance = relationship(
        "Attendance",
        back_populates="email_logs",
    )

    def to_dict(self):
        return {
            "id": self.id,
            "attendance_id": self.attendance_id,
            "recipient_email": self.recipient_email,
            "email_type": self.email_type,
            "status": self.status,
            "sent_at": (
                self.sent_at.strftime("%Y-%m-%d %H:%M:%S")
                if self.sent_at else None
            ),
            "error_message": self.error_message,
        }