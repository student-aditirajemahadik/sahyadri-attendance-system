
import os
import base64
import time
from io import BytesIO

import numpy as np
import cv2
from sqlalchemy.orm import Session

from models import FaceEmbedding

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "face_models")

os.makedirs(MODELS_DIR, exist_ok=True)

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface.onnx")


class FaceEngine:
    def __init__(self):
        self.detector = None
        self.recognizer = None
        self.initialized = False
        self.init_error = None
        self.registered_embeddings = {}

        # Load models only. Database loading happens after startup.
        self.load_models()

    def load_models(self):
        """Loads OpenCV YuNet and SFace ONNX neural networks."""
        try:
            if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
                raise FileNotFoundError(f"Model files not found in {MODELS_DIR}")

            self.detector = cv2.FaceDetectorYN_create(
                YUNET_PATH,
                "",
                (320, 320),
                0.45,
                0.3,
                5000
            )

            self.recognizer = cv2.FaceRecognizerSF_create(SFACE_PATH, "")

            self.initialized = True
            self.init_error = None
            print("[DEBUG FaceEngine] YuNet and SFace initialized successfully.")

        except Exception as e:
            self.initialized = False
            self.init_error = str(e)
            print(f"[DEBUG FaceEngine] Error initializing models: {e}")

    def decode_base64_image(self, base64_str: str) -> np.ndarray:
        """Decodes base64 image into OpenCV BGR format."""
        if not base64_str or not isinstance(base64_str, str):
            raise ValueError("Empty or invalid image data provided.")

        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]

        img_bytes = base64.b64decode(base64_str)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Failed to decode image into a valid OpenCV image.")

        return img_bgr

    def detect_faces(self, image_bgr: np.ndarray):
        """Detects faces using YuNet."""
        if not self.initialized:
            raise RuntimeError("Face engine models not initialized.")

        h, w, _ = image_bgr.shape
        if w <= 0 or h <= 0:
            return None

        self.detector.setInputSize((int(w), int(h)))
        _, faces = self.detector.detect(image_bgr)
        return faces

    def verify_single_frame(self, image_bgr: np.ndarray) -> dict:
        """Verifies a single captured frame."""
        h, w, c = image_bgr.shape
        faces = self.detect_faces(image_bgr)

        if faces is None or len(faces) == 0:
            return {
                "detected": False,
                "face_count": 0,
                "image_width": w,
                "image_height": h,
                "message": "No face detected in frame. Please center face and ensure adequate lighting."
            }

        best_face = max(faces, key=lambda f: f[-1] * (f[2] * f[3]))
        box = [
            int(best_face[0]),
            int(best_face[1]),
            int(best_face[2]),
            int(best_face[3])
        ]

        score = float(best_face[-1])
        aligned_face = self.recognizer.alignCrop(image_bgr, best_face)
        _, crop_buf = cv2.imencode(".jpg", aligned_face)

        crop_b64 = (
            "data:image/jpeg;base64,"
            + base64.b64encode(crop_buf).decode("utf-8")
        )

        return {
            "detected": True,
            "face_count": len(faces),
            "image_width": w,
            "image_height": h,
            "box": {
                "x": box[0],
                "y": box[1],
                "width": box[2],
                "height": box[3]
            },
            "score": round(score, 3),
            "face_crop_preview": crop_b64,
            "message": f"Face detected successfully (Confidence: {round(score * 100, 1)}%)"
        }

    def save_student_features(
        self,
        db: Session,
        student_id: int,
        image_list_base64: list
    ):
        """
        Extracts face embeddings and stores them in the database.
        The caller controls the transaction and commits.
        """
        student_embeddings = []
        debug_logs = []

        print(
            f"[DEBUG FaceEngine] Generating embeddings for student "
            f"{student_id} from {len(image_list_base64)} frames."
        )

        for idx, b64_img in enumerate(image_list_base64):
            try:
                img_bgr = self.decode_base64_image(b64_img)
                h, w, _ = img_bgr.shape
                faces = self.detect_faces(img_bgr)

                if faces is not None and len(faces) > 0:
                    best_face = max(
                        faces,
                        key=lambda f: f[-1] * (f[2] * f[3])
                    )

                    aligned_face = self.recognizer.alignCrop(img_bgr, best_face)
                    feat = self.recognizer.feature(aligned_face)

                    student_embeddings.append(feat.copy())

                    box = [
                        int(best_face[0]),
                        int(best_face[1]),
                        int(best_face[2]),
                        int(best_face[3])
                    ]

                    debug_logs.append(
                        f"Frame #{idx + 1}: {w}x{h}, face at {box}, "
                        f"score={best_face[-1]:.3f}."
                    )
                else:
                    debug_logs.append(f"Frame #{idx + 1}: No face detected.")

            except Exception as e:
                debug_logs.append(
                    f"Frame #{idx + 1}: Extraction error: {str(e)}"
                )

        for log in debug_logs:
            print(f"[DEBUG FaceEngine] {log}")

        if not student_embeddings:
            raise ValueError(
                f"No face could be detected in any of the "
                f"{len(image_list_base64)} captured registration frames. "
                "Please position the face clearly and ensure sufficient lighting."
            )

        embedding_array = np.asarray(student_embeddings, dtype=np.float32)

        buffer = BytesIO()
        np.save(buffer, embedding_array, allow_pickle=False)
        embedding_bytes = buffer.getvalue()

        existing = db.query(FaceEmbedding).filter(
            FaceEmbedding.student_id == student_id
        ).first()

        if existing:
            existing.embedding_data = embedding_bytes
        else:
            db.add(
                FaceEmbedding(
                    student_id=student_id,
                    embedding_data=embedding_bytes
                )
            )

        # Flush ensures SQL errors surface before the caller commits.
        db.flush()

        # Cache is updated after the caller successfully commits.
        return student_embeddings

    def cache_student_features(self, student_id: int, embeddings: list):
        """Updates the in-memory cache after a successful database commit."""
        self.registered_embeddings[student_id] = embeddings
        print(
            f"[DEBUG FaceEngine] Cached {len(embeddings)} embeddings "
            f"for student {student_id}."
        )

    def delete_student_features(self, db: Session, student_id: int):
        """Deletes the student's database embedding; caller commits."""
        existing = db.query(FaceEmbedding).filter(
            FaceEmbedding.student_id == student_id
        ).first()

        if existing:
            db.delete(existing)

        db.flush()

    def remove_student_from_cache(self, student_id: int):
        """Removes the student from the in-memory recognition cache."""
        self.registered_embeddings.pop(student_id, None)
        print(f"[DEBUG FaceEngine] Removed student {student_id} from cache.")

    def reload_registered_faces(self, db: Session):
        """Loads all database embeddings into the in-memory cache."""
        self.registered_embeddings = {}

        records = db.query(FaceEmbedding).all()

        for record in records:
            try:
                buffer = BytesIO(record.embedding_data)
                arr = np.load(buffer, allow_pickle=False)

                if arr.ndim == 3 and arr.shape[1] == 1 and arr.shape[2] == 128:
                    self.registered_embeddings[record.student_id] = [
                        feature.astype(np.float32, copy=True) for feature in arr
                    ]
                elif arr.ndim == 2 and arr.shape[1] == 128:
                    self.registered_embeddings[record.student_id] = [
                        feature.reshape(1, 128).astype(np.float32, copy=True)
                        for feature in arr
                    ]
                else:
                    raise ValueError(
                        f"Unexpected embedding shape: {arr.shape}"
                    )

            except Exception as e:
                print(
                    f"[DEBUG FaceEngine] Could not load embedding "
                    f"for student {record.student_id}: {e}"
                )

        print(
            f"[DEBUG FaceEngine] Loaded embeddings for "
            f"{len(self.registered_embeddings)} students."
        )

    def match_feature(self, query_feature: np.ndarray, students_db_map: dict) -> tuple:
        """Compares query features against registered SFace embeddings."""
        best_student_id = None
        best_score = -1.0
        COSINE_THRESHOLD = 0.363

        for student_id, feature_list in self.registered_embeddings.items():
            if student_id not in students_db_map:
                continue

            for reg_feat in feature_list:
                score = self.recognizer.match(
                    query_feature,
                    reg_feat,
                    cv2.FaceRecognizerSF_FR_COSINE
                )

                if score > best_score:
                    best_score = score
                    best_student_id = student_id

        if best_student_id is not None and best_score >= COSINE_THRESHOLD:
            conf_pct = min(
                99.5,
                max(
                    65.0,
                    65.0 + (
                        (best_score - 0.363) / (0.80 - 0.363)
                    ) * 34.5
                )
            )

            return (
                True,
                best_student_id,
                round(conf_pct, 1),
                round(best_score, 4)
            )

        conf_pct = (
            round(max(0.0, (best_score / COSINE_THRESHOLD) * 50.0), 1)
            if best_score > 0 else 0.0
        )

        return False, None, conf_pct, round(best_score, 4)

    def recognize_frame(self, image_bgr: np.ndarray, students_db_map: dict) -> dict:
        """Detects faces and matches them against registered embeddings."""
        t0 = time.time()
        faces = self.detect_faces(image_bgr)
        processed_ms = round((time.time() - t0) * 1000, 1)

        if faces is None or len(faces) == 0:
            return {
                "faces_detected": 0,
                "matches": [],
                "processed_time_ms": processed_ms,
                "message": "No face detected in frame."
            }

        matches = []

        for face in faces:
            box = {
                "x": max(0, int(face[0])),
                "y": max(0, int(face[1])),
                "width": int(face[2]),
                "height": int(face[3])
            }

            aligned_face = self.recognizer.alignCrop(image_bgr, face)
            feat = self.recognizer.feature(aligned_face)

            is_matched, student_id, conf_pct, score = self.match_feature(
                feat,
                students_db_map
            )

            if is_matched and student_id in students_db_map:
                student = students_db_map[student_id]

                matches.append({
                    "box": box,
                    "recognized": True,
                    "student_id": student.id,
                    "student_name": student.name,
                    "roll_number": student.roll_number,
                    "department": student.department,
                    "year": getattr(student, "year", "1st Year"),
                    "student_email": getattr(student, "student_email", ""),
                    "parent_email": getattr(student, "parent_email", ""),
                    "confidence": conf_pct,
                    "distance": score
                })
            else:
                matches.append({
                    "box": box,
                    "recognized": False,
                    "student_id": None,
                    "student_name": "Unknown",
                    "roll_number": None,
                    "department": None,
                    "year": None,
                    "student_email": None,
                    "parent_email": None,
                    "confidence": conf_pct,
                    "distance": score
                })

        recognized_count = sum(
            1 for match in matches if match["recognized"]
        )

        message = (
            f"{len(matches)} face(s) detected. {recognized_count} recognized."
            if recognized_count > 0
            else "Face detected, but not registered in database."
        )

        return {
            "faces_detected": len(matches),
            "matches": matches,
            "processed_time_ms": processed_ms,
            "message": message
        }


# Global singleton instance
face_engine = FaceEngine()
