
import os
import shutil
from datetime import datetime
from typing import Optional, List

from fastapi import FastAPI, Depends, HTTPException, Query, status, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from sqlalchemy.orm import Session
from sqlalchemy import desc, func
from sqlalchemy.exc import IntegrityError

from database import (
    get_db,
    init_db,
    get_db_status,
    DB_PATH,
    SessionLocal,
    IS_SQLITE,
    IS_POSTGRES,
    DATABASE_TYPE,
    redact_error_message
)

from models import Student, Attendance, EmailLog, FaceEmbedding

from schemas import (
    StudentRegisterRequest,
    StudentUpdateRequest,
    StudentFaceUpdateRequest,
    StudentResponse,
    AttendanceMarkRequest,
    AttendanceResponse,
    RecognizeFrameRequest,
    RecognizeFrameResponse,
    DatabaseStatusResponse,
    SystemHealthResponse,
    DashboardStatisticsResponse,
    DepartmentCount,
    YearCount,
    DepartmentYearAttendanceCount,
    TestEmailRequest,
    TestEmailResponse,
    EmailLogResponse,
    EmailConfigResponse,
    EmailRetryResponse,
    AttendanceNotificationSummaryItem,
    EmailSummaryResponse
)

from face_engine import face_engine

from email_service import (
    get_email_system_status,
    print_startup_diagnostics,
    send_attendance_notification_flow,
    send_test_email_flow,
    retry_email_log_flow
)


# ============================================================
# OFFICIAL DEPARTMENTS
# ============================================================

OFFICIAL_DEPARTMENTS = [
    "Computer Engineering",
    "Data Science & Artificial Intelligence",
    "Information Technology",
    "Mechanical Engineering",
    "Civil Engineering",
    "Electrical Engineering",
    "Electronics & Telecommunication Engineering"
]


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Sahyadri Polytechnic - Smart Attendance System API",
    description=(
        "Real working face-recognition attendance backend powered by "
        "SQLite/PostgreSQL, OpenCV YuNet/SFace, and Gmail SMTP / API (OAuth2)"
    ),
    version="2.4.0"
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

DEFAULT_ALLOWED_ORIGINS = [
    "https://sahyadri-smart-attendance.vercel.app",
    "https://sarveshgujar.github.io",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _get_allowed_origins() -> List[str]:
    raw_origins = os.getenv("ALLOWED_ORIGINS", "").strip()

    if not raw_origins:
        return DEFAULT_ALLOWED_ORIGINS

    parsed = [
        origin.strip().rstrip("/")
        for origin in raw_origins.split(",")
        if origin.strip()
    ]

    return parsed or DEFAULT_ALLOWED_ORIGINS


app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def startup_event():
    # Initialize database tables
    init_db()

    # Load saved face embeddings from the database into memory
    with SessionLocal() as db:
        face_engine.reload_registered_faces(db)

    print_startup_diagnostics()

    print(
        f"[Server] Sahyadri Polytechnic Smart Attendance API "
        f"is running with {DATABASE_TYPE} & OpenCV YuNet/SFace."
    )


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():
    email_status = get_email_system_status()

    return {
        "institution": "SAHYADRI POLYTECHNIC, SAWARDE",
        "system": "AI & Data Science Powered Smart Attendance System",
        "database": (
            DATABASE_TYPE
            if IS_POSTGRES
            else "SQLite 3 (Local)"
        ),
        "email_provider": email_status["active_provider"],
        "email_configured": email_status["email_configured"],
        "api_docs": "/docs",
        "status": "Online"
    }


# ============================================================
# DEPARTMENTS
# ============================================================

@app.get("/api/departments")
def get_departments():
    """Returns official departments list."""

    return {
        "departments": OFFICIAL_DEPARTMENTS,
        "years": ["1st Year", "2nd Year", "3rd Year"]
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health", response_model=SystemHealthResponse)
def get_health(db: Session = Depends(get_db)):

    db_stat = get_db_status()

    return {
        "backend": "running",
        "database": db_stat,
        "face_engine": {
            "initialized": face_engine.initialized,
            "detector": "OpenCV YuNet (ONNX)",
            "recognizer": "OpenCV SFace (ONNX Deep Embeddings)",
            "models_loaded": face_engine.initialized,
            "error": face_engine.init_error
        },
        "total_registered_faces": len(
            face_engine.registered_embeddings
        ),
        "email_system": get_email_system_status(),
    }


# ============================================================
# DATABASE STATUS
# ============================================================

@app.get(
    "/api/database-status",
    response_model=DatabaseStatusResponse
)
def api_database_status():
    """Returns database connection status, table counts, and size."""

    return get_db_status()


# ============================================================
# FRAME VERIFICATION & PREVIEW
# ============================================================

@app.post("/api/verify-frame")
def verify_frame(payload: RecognizeFrameRequest):

    """
    Validates a captured frame in real time and returns
    bounding box + face crop preview.

    Used by the registration modal to give instant visual
    feedback before submission.
    """

    try:
        img_bgr = face_engine.decode_base64_image(
            payload.image
        )

        verification = face_engine.verify_single_frame(
            img_bgr
        )

        return verification

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Image verification error: {str(e)}"
        )


# ============================================================
# STUDENT MANAGEMENT
# ============================================================

@app.get(
    "/api/students",
    response_model=List[StudentResponse]
)
def list_students(
    department: Optional[str] = Query(
        None,
        description="Filter by department"
    ),
    year: Optional[str] = Query(
        None,
        description="Filter by year"
    ),
    search: Optional[str] = Query(
        None,
        description="Search by name, roll, or email"
    ),
    db: Session = Depends(get_db)
):

    query = db.query(Student)

    if department and department.strip():
        query = query.filter(
            Student.department == department.strip()
        )

    if year and year.strip():
        query = query.filter(
            Student.year == year.strip()
        )

    if search and search.strip():

        term = f"%{search.strip()}%"

        query = query.filter(
            (Student.name.ilike(term)) |
            (Student.roll_number.ilike(term)) |
            (Student.student_email.ilike(term)) |
            (Student.parent_email.ilike(term))
        )

    students = query.order_by(Student.id.asc()).all()

    return [
        student.to_dict()
        for student in students
    ]


@app.get(
    "/api/students/{student_id}",
    response_model=StudentResponse
)
def get_student(
    student_id: int,
    db: Session = Depends(get_db)
):

    student = (
        db.query(Student)
        .filter(Student.id == student_id)
        .first()
    )

    if not student:
        raise HTTPException(
            status_code=404,
            detail=f"Student with ID {student_id} not found."
        )

    return student.to_dict()


# ============================================================
# REGISTER STUDENT
# ============================================================

@app.post(
    "/api/students/register",
    response_model=StudentResponse,
    status_code=status.HTTP_201_CREATED
)
def register_student(
    payload: StudentRegisterRequest,
    db: Session = Depends(get_db)
):

    """
    Registers a new student.

    1. Validates roll number uniqueness.
    2. Validates academic information.
    3. Extracts facial embeddings using OpenCV YuNet + SFace.
    4. Saves student information and face embeddings
       in the same database transaction.
    """

    existing = (
        db.query(Student)
        .filter(
            Student.roll_number == payload.roll_number.strip()
        )
        .first()
    )

    if existing:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Student with Roll Number "
                f"'{payload.roll_number}' is already registered "
                f"(ID: {existing.id}, Name: {existing.name})."
            )
        )

    new_student = Student(
        roll_number=payload.roll_number.strip(),
        name=payload.name.strip(),
        department=payload.department.strip(),
        year=payload.year.strip(),
        student_email=payload.student_email.strip(),
        parent_email=payload.parent_email.strip(),
        created_at=datetime.now()
    )

    db.add(new_student)

    try:
        # Obtain student ID without committing yet
        db.flush()

        # Extract and save embeddings into the database
        embeddings = face_engine.save_student_features(
            db,
            new_student.id,
            payload.face_images
        )

        # No local face file is required
        new_student.face_data_path = None

        # Commit student and embeddings together
        db.commit()

        db.refresh(new_student)

        # Update in-memory recognition cache after commit
        face_engine.cache_student_features(
            new_student.id,
            embeddings
        )

    except Exception as e:

        db.rollback()

        raise HTTPException(
            status_code=400,
            detail=f"Face extraction failed: {redact_error_message(e)}"
        )

    return new_student.to_dict()


# ============================================================
# UPDATE STUDENT INFORMATION
# ============================================================

@app.put(
    "/api/students/{student_id}",
    response_model=StudentResponse
)
def update_student(
    student_id: int,
    payload: StudentUpdateRequest,
    db: Session = Depends(get_db)
):

    student = (
        db.query(Student)
        .filter(Student.id == student_id)
        .first()
    )

    if not student:
        raise HTTPException(
            status_code=404,
            detail=f"Student with ID {student_id} not found."
        )

    if payload.roll_number.strip() != student.roll_number:

        existing = (
            db.query(Student)
            .filter(
                Student.roll_number == payload.roll_number.strip(),
                Student.id != student_id
            )
            .first()
        )

        if existing:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Roll Number '{payload.roll_number}' "
                    f"is already in use by student "
                    f"{existing.name} (ID: {existing.id})."
                )
            )

    student.name = payload.name.strip()
    student.roll_number = payload.roll_number.strip()
    student.department = payload.department.strip()
    student.year = payload.year.strip()
    student.student_email = payload.student_email.strip()
    student.parent_email = payload.parent_email.strip()

    db.commit()
    db.refresh(student)

    return student.to_dict()


# ============================================================
# UPDATE STUDENT FACE
# ============================================================

@app.post("/api/students/{student_id}/face")
def update_student_face(
    student_id: int,
    payload: StudentFaceUpdateRequest,
    db: Session = Depends(get_db)
):

    """Re-registers / updates facial embeddings in the database."""

    student = (
        db.query(Student)
        .filter(Student.id == student_id)
        .first()
    )

    if not student:
        raise HTTPException(
            status_code=404,
            detail=f"Student with ID {student_id} not found."
        )

    try:

        embeddings = face_engine.save_student_features(
            db,
            student.id,
            payload.face_images
        )

        student.face_data_path = None

        db.commit()

        db.refresh(student)

        face_engine.cache_student_features(
            student.id,
            embeddings
        )

        return {
            "success": True,
            "message": (
                f"Face embeddings updated successfully for "
                f"{student.name} ({student.roll_number})."
            ),
            "student": student.to_dict()
        }

    except Exception as e:

        db.rollback()

        raise HTTPException(
            status_code=400,
            detail=f"Face update failed: {redact_error_message(e)}"
        )


# ============================================================
# DELETE STUDENT
# ============================================================

@app.delete("/api/students/{student_id}")
def delete_student(
    student_id: int,
    db: Session = Depends(get_db)
):

    """
    Deletes a student profile and associated database face
    embeddings while preserving historical attendance records.
    """

    student = (
        db.query(Student)
        .filter(Student.id == student_id)
        .first()
    )

    if not student:
        raise HTTPException(
            status_code=404,
            detail=f"Student with ID {student_id} not found."
        )

    student_name = student.name

    try:

        # Preserve historical attendance information
        attendances = (
            db.query(Attendance)
            .filter(Attendance.student_id == student_id)
            .all()
        )

        for att in attendances:

            att.student_name = student.name
            att.roll_number = student.roll_number
            att.department = student.department
            att.year = student.year
            att.student_id = None

        # Delete database face embedding
        face_engine.delete_student_features(
            db,
            student_id
        )

        # Delete student record
        db.delete(student)

        db.commit()

        # Remove from in-memory recognition cache
        face_engine.remove_student_from_cache(
            student_id
        )

    except Exception as e:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Student deletion failed: {redact_error_message(e)}"
        )

    return {
        "success": True,
        "message": (
            f"Student '{student_name}' (ID: {student_id}) "
            f"deleted successfully. Historical attendance preserved."
        )
    }


# ============================================================
# LIVE FACE RECOGNITION
# ============================================================

@app.post(
    "/api/recognize",
    response_model=RecognizeFrameResponse
)
def recognize_camera_frame(
    payload: RecognizeFrameRequest,
    db: Session = Depends(get_db)
):

    """
    Accepts a live webcam video frame from frontend.

    1. Runs OpenCV YuNet face detection.
    2. Runs SFace feature extraction.
    3. Matches against registered students.
    4. Returns recognition and student details.
    """

    try:

        img_bgr = face_engine.decode_base64_image(
            payload.image
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid image format: {str(e)}"
        )

    all_students = db.query(Student).all()

    students_map = {
        student.id: student
        for student in all_students
    }

    result = face_engine.recognize_frame(
        img_bgr,
        students_map
    )

    return result


# ============================================================
# ATTENDANCE MARKING
# ============================================================

@app.post("/api/attendance/mark")
def mark_attendance(
    payload: AttendanceMarkRequest,
    db: Session = Depends(get_db)
):

    """
    Marks attendance for a recognized student.

    Saves attendance first and then sends email notifications.
    """

    student = (
        db.query(Student)
        .filter(Student.id == payload.student_id)
        .first()
    )

    if not student:
        raise HTTPException(
            status_code=404,
            detail=f"Student ID {payload.student_id} not found."
        )

    today_date = (
        payload.date
        if payload.date
        else datetime.now().strftime("%Y-%m-%d")
    )

    current_time = (
        payload.time
        if payload.time
        else datetime.now().strftime("%H:%M:%S")
    )

    existing = (
        db.query(Attendance)
        .filter(
            Attendance.student_id == student.id,
            Attendance.date == today_date
        )
        .first()
    )

    if existing:

        print(
            f"[ATTENDANCE] Duplicate check: "
            f"{student.name} ({student.roll_number}) "
            f"already marked today at {existing.time}. "
            f"Skipping email."
        )

        return {
            "success": False,
            "duplicate": True,
            "message": (
                f"Attendance already marked for "
                f"{student.name} ({student.roll_number}) "
                f"today at {existing.time}."
            ),
            "record": existing.to_dict(),
            "email_status": existing.email_status
        }

    status_val = payload.status or "Present"

    print(
        f"[ATTENDANCE] Student recognized: "
        f"{student.name} ({student.roll_number})"
    )

    attendance_entry = Attendance(
        student_id=student.id,
        student_name=student.name,
        roll_number=student.roll_number,
        department=student.department,
        year=student.year,
        date=today_date,
        time=current_time,
        status=status_val,
        email_status="Pending",
        created_at=datetime.now()
    )

    db.add(attendance_entry)

    try:

        db.commit()
        db.refresh(attendance_entry)

    except IntegrityError:

        db.rollback()

        existing_after = (
            db.query(Attendance)
            .filter(
                Attendance.student_id == student.id,
                Attendance.date == today_date
            )
            .first()
        )

        return {
            "success": False,
            "duplicate": True,
            "message": (
                f"Attendance already marked for "
                f"{student.name} ({student.roll_number}) today."
            ),
            "record": (
                existing_after.to_dict()
                if existing_after
                else None
            ),
            "email_status": (
                existing_after.email_status
                if existing_after
                else "Pending"
            )
        }

    print(
        f"[ATTENDANCE] Attendance saved: "
        f"ID #{attendance_entry.id}"
    )

    # Send notifications after attendance has been saved
    try:

        email_result = send_attendance_notification_flow(
            db=db,
            attendance_record=attendance_entry,
            student_record=student
        )

    except Exception as ex:

        safe_err = redact_error_message(ex)
        print(
            f"[EMAIL] Unexpected error during notification "
            f"dispatch (attendance preserved): {safe_err}"
        )

        try:

            attendance_entry.email_status = (
                f"FAILED ({safe_err[:45]})"
            )

            db.commit()

        except Exception:

            db.rollback()

        email_result = {
            "success": False,
            "status": attendance_entry.email_status,
            "student_email_status": "FAILED",
            "parent_email_status": "FAILED",
            "sent_count": 0,
            "failed_count": 2,
            "errors": [safe_err],
        }

    db.refresh(attendance_entry)

    return {
        "success": True,
        "duplicate": False,
        "message": (
            f"✓ Attendance successfully marked for "
            f"{student.name} ({student.roll_number}) - "
            f"{student.department}, {student.year}!"
        ),
        "record": attendance_entry.to_dict(),
        "email_status": attendance_entry.email_status,
        "email_details": email_result
    }


# ============================================================
# ATTENDANCE HISTORY
# ============================================================

@app.get(
    "/api/attendance",
    response_model=List[AttendanceResponse]
)
def get_attendance(
    department: Optional[str] = Query(None),
    year: Optional[str] = Query(None),
    date: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):

    query = (
        db.query(Attendance)
        .outerjoin(
            Student,
            Attendance.student_id == Student.id
        )
    )

    if date and date.strip():
        query = query.filter(
            Attendance.date == date.strip()
        )

    if status and status.strip():
        query = query.filter(
            Attendance.status == status.strip()
        )

    if department and department.strip():

        dept_term = department.strip()

        query = query.filter(
            (Attendance.department == dept_term) |
            (Student.department == dept_term)
        )

    if year and year.strip():

        year_term = year.strip()

        query = query.filter(
            (Attendance.year == year_term) |
            (Student.year == year_term)
        )

    if search and search.strip():

        search_term = f"%{search.strip()}%"

        query = query.filter(
            (Attendance.student_name.ilike(search_term)) |
            (Attendance.roll_number.ilike(search_term)) |
            (Student.name.ilike(search_term)) |
            (Student.roll_number.ilike(search_term))
        )

    records = (
        query
        .order_by(
            desc(Attendance.date),
            desc(Attendance.time)
        )
        .all()
    )

    return [
        record.to_dict()
        for record in records
    ]


# ============================================================
# TODAY'S ATTENDANCE
# ============================================================

@app.get("/api/attendance/today")
def get_today_attendance(
    db: Session = Depends(get_db)
):

    today_date = datetime.now().strftime("%Y-%m-%d")

    records = (
        db.query(Attendance)
        .filter(Attendance.date == today_date)
        .order_by(desc(Attendance.time))
        .all()
    )

    total_students = db.query(Student).count()

    present_count = len(records)

    late_count = sum(
        1 for record in records
        if record.status == "Late"
    )

    attendance_rate = (
        round((present_count / total_students * 100), 1)
        if total_students > 0
        else 0.0
    )

    return {
        "date": today_date,
        "total_students": total_students,
        "present_today": present_count,
        "absent_today": max(
            0,
            total_students - present_count
        ),
        "late_today": late_count,
        "attendance_rate_percent": attendance_rate,
        "records": [
            record.to_dict()
            for record in records
        ]
    }


# ============================================================
# DASHBOARD STATISTICS
# ============================================================

@app.get(
    "/api/statistics",
    response_model=DashboardStatisticsResponse
)
def get_dashboard_statistics(
    db: Session = Depends(get_db)
):

    today_date = datetime.now().strftime("%Y-%m-%d")

    total_students = db.query(Student).count()

    first_year_students = (
        db.query(Student)
        .filter(Student.year == "1st Year")
        .count()
    )

    second_year_students = (
        db.query(Student)
        .filter(Student.year == "2nd Year")
        .count()
    )

    third_year_students = (
        db.query(Student)
        .filter(Student.year == "3rd Year")
        .count()
    )

    today_records = (
        db.query(Attendance)
        .filter(Attendance.date == today_date)
        .order_by(desc(Attendance.time))
        .all()
    )

    present_today = len(today_records)

    late_today = sum(
        1 for record in today_records
        if record.status == "Late"
    )

    absent_today = max(
        0,
        total_students - present_today
    )

    attendance_rate = (
        round((present_today / total_students * 100), 1)
        if total_students > 0
        else 0.0
    )

    # Department-wise student counts
    dept_rows = (
        db.query(
            Student.department,
            func.count(Student.id)
        )
        .group_by(Student.department)
        .all()
    )

    dept_counts = [
        DepartmentCount(
            department=row[0] or "Unassigned",
            count=row[1]
        )
        for row in dept_rows
    ]

    # Year-wise student counts
    year_rows = (
        db.query(
            Student.year,
            func.count(Student.id)
        )
        .group_by(Student.year)
        .all()
    )

    year_counts = [
        YearCount(
            year=row[0] or "Unassigned",
            count=row[1]
        )
        for row in year_rows
    ]

    # Department + Year breakdown
    matrix = []

    matrix_rows = (
        db.query(
            Student.department,
            Student.year,
            func.count(Student.id)
        )
        .group_by(
            Student.department,
            Student.year
        )
        .all()
    )

    # Map today's attendance by department and year
    att_map = {}

    for record in today_records:

        dept_name = (
            record.student.department
            if record.student
            else (record.department or "Unknown")
        )

        year_name = (
            record.student.year
            if record.student
            else (record.year or "Unknown")
        )

        key = (dept_name, year_name)

        att_map[key] = att_map.get(key, 0) + 1

    for dept_name, year_name, student_count in matrix_rows:

        present = att_map.get(
            (dept_name, year_name),
            0
        )

        matrix.append(
            DepartmentYearAttendanceCount(
                department=dept_name or "Unknown",
                year=year_name or "Unknown",
                total_students=student_count,
                present_today=present,
                absent_today=max(
                    0,
                    student_count - present
                ),
                attendance_rate=(
                    round(
                        (present / student_count * 100),
                        1
                    )
                    if student_count > 0
                    else 0.0
                )
            )
        )

    return DashboardStatisticsResponse(
        date=today_date,
        total_students=total_students,
        first_year_students=first_year_students,
        second_year_students=second_year_students,
        third_year_students=third_year_students,
        present_today=present_today,
        absent_today=absent_today,
        late_today=late_today,
        attendance_rate_percent=attendance_rate,
        department_counts=dept_counts,
        year_counts=year_counts,
        department_year_attendance=matrix,
        recent_records=[
            record.to_dict()
            for record in today_records[:15]
        ]
    )


# ============================================================
# EMAIL CONFIGURATION
# ============================================================

@app.get(
    "/api/email/config",
    response_model=EmailConfigResponse
)
def get_email_config():

    """Returns safe email configuration status."""

    return get_email_system_status()


# ============================================================
# TEST EMAIL
# ============================================================

@app.post(
    "/api/email/test",
    response_model=TestEmailResponse
)
def test_email_endpoint(
    payload: TestEmailRequest,
    db: Session = Depends(get_db)
):

    provider_label = get_email_system_status()[
        "active_provider"
    ]

    res = send_test_email_flow(
        payload.recipient_email,
        db
    )

    if res["success"]:

        return {
            "success": True,
            "message": (
                f"Test email sent successfully to "
                f"{payload.recipient_email} via {provider_label}."
            ),
            "provider_status": "SENT",
            "email_id": res.get("email_id")
        }

    return {
        "success": False,
        "message": (
            f"Failed to deliver test email to "
            f"{payload.recipient_email}."
        ),
        "error": (
            res.get("error_message") or
            f"Unknown {provider_label} error."
        ),
        "provider_status": "FAILED"
    }


# ============================================================
# EMAIL LOGS
# ============================================================

@app.get(
    "/api/email/logs",
    response_model=List[EmailLogResponse]
)
def get_email_logs(
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db)
):

    logs = (
        db.query(EmailLog)
        .order_by(
            desc(EmailLog.sent_at),
            desc(EmailLog.id)
        )
        .limit(limit)
        .all()
    )

    return [
        log.to_dict()
        for log in logs
    ]


# ============================================================
# EMAIL SUMMARY
# ============================================================

@app.get(
    "/api/email/summary",
    response_model=EmailSummaryResponse
)
def get_email_summary(
    limit: int = Query(25, ge=1, le=100),
    db: Session = Depends(get_db)
):

    total_emails = db.query(EmailLog).count()

    successful_deliveries = (
        db.query(EmailLog)
        .filter(EmailLog.status == "SENT")
        .count()
    )

    failed_deliveries = (
        db.query(EmailLog)
        .filter(EmailLog.status == "FAILED")
        .count()
    )

    not_sent_count = (
        db.query(EmailLog)
        .filter(EmailLog.status == "NOT_SENT")
        .count()
    )

    recent_attendances = (
        db.query(Attendance)
        .order_by(
            desc(Attendance.date),
            desc(Attendance.time),
            desc(Attendance.id)
        )
        .limit(limit)
        .all()
    )

    att_ids = [
        attendance.id
        for attendance in recent_attendances
    ]

    logs_by_att = {}

    if att_ids:

        att_logs = (
            db.query(EmailLog)
            .filter(
                EmailLog.attendance_id.in_(att_ids)
            )
            .order_by(desc(EmailLog.id))
            .all()
        )

        for log in att_logs:

            bucket = logs_by_att.setdefault(
                log.attendance_id,
                {}
            )

            if (
                log.email_type in ("STUDENT", "PARENT")
                and log.email_type not in bucket
            ):
                bucket[log.email_type] = log

    items = []

    for attendance in recent_attendances:

        rec = attendance.to_dict()

        bucket = logs_by_att.get(
            attendance.id,
            {}
        )

        student_log = bucket.get("STUDENT")
        parent_log = bucket.get("PARENT")

        student_email_fallback = (
            attendance.student.student_email
            if attendance.student
            else None
        )

        parent_email_fallback = (
            attendance.student.parent_email
            if attendance.student
            else None
        )

        legacy_sent = (
            (attendance.email_status or "").startswith("Delivered")
            or
            (attendance.email_status or "").startswith("SENT")
        )

        default_status = (
            "SENT"
            if legacy_sent
            else "NOT_SENT"
        )

        items.append(
            AttendanceNotificationSummaryItem(
                attendance_id=attendance.id,
                student_id=attendance.student_id,
                student_name=rec["student_name"],
                roll_number=rec["roll_number"],
                date=attendance.date,
                time=attendance.time,
                attendance_status=attendance.status,
                overall_email_status=(
                    attendance.email_status or "Pending"
                ),

                student_email=(
                    student_log.recipient_email
                    if student_log
                    else student_email_fallback
                ),

                student_email_status=(
                    student_log.status
                    if student_log
                    else default_status
                ),

                student_log_id=(
                    student_log.id
                    if student_log
                    else None
                ),

                student_sent_at=(
                    student_log.sent_at.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                    if student_log and student_log.sent_at
                    else None
                ),

                student_error=(
                    student_log.error_message
                    if student_log
                    else None
                ),

                parent_email=(
                    parent_log.recipient_email
                    if parent_log
                    else parent_email_fallback
                ),

                parent_email_status=(
                    parent_log.status
                    if parent_log
                    else default_status
                ),

                parent_log_id=(
                    parent_log.id
                    if parent_log
                    else None
                ),

                parent_sent_at=(
                    parent_log.sent_at.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                    if parent_log and parent_log.sent_at
                    else None
                ),

                parent_error=(
                    parent_log.error_message
                    if parent_log
                    else None
                ),
            )
        )

    return EmailSummaryResponse(
        total_emails=total_emails,
        successful_deliveries=successful_deliveries,
        failed_deliveries=failed_deliveries,
        not_sent_count=not_sent_count,
        attendance_notifications=items,
    )


# ============================================================
# RETRY EMAIL
# ============================================================

@app.post(
    "/api/email/retry/{log_id}",
    response_model=EmailRetryResponse
)
def retry_email_notification(
    log_id: int,
    db: Session = Depends(get_db)
):

    res = retry_email_log_flow(
        db,
        log_id
    )

    if not res.get("found"):

        raise HTTPException(
            status_code=404,
            detail=res.get(
                "message",
                "Email log not found."
            )
        )

    return EmailRetryResponse(
        success=bool(res.get("success")),
        already_sent=bool(
            res.get("already_sent", False)
        ),
        message=res.get("message", ""),
        status=res.get("status", "FAILED"),
        error=res.get("error"),
    )


# ============================================================
# DATABASE BACKUP
# ============================================================

@app.get("/api/backup")
def backup_database():

    """
    Creates a local SQLite database backup.

    PostgreSQL backups must be managed through the
    database provider's backup/export facilities.
    """

    if IS_POSTGRES:

        raise HTTPException(
            status_code=501,
            detail=(
                "File-based .db backup is only available when using "
                "local SQLite. For PostgreSQL (Supabase), use Supabase "
                "Dashboard backups/exports or pg_dump."
            )
        )

    if not os.path.exists(DB_PATH):

        raise HTTPException(
            status_code=404,
            detail="attendance.db does not exist yet."
        )

    backup_filename = (
        f"attendance_backup_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    )

    backup_path = os.path.join(
        os.path.dirname(DB_PATH),
        backup_filename
    )

    shutil.copyfile(
        DB_PATH,
        backup_path
    )

    return FileResponse(
        path=backup_path,
        filename=backup_filename,
        media_type="application/octet-stream"
    )


# ============================================================
# LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
