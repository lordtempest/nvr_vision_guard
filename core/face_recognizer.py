import cv2
import numpy as np
import json
import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from config import TARGETS_DIR, DEFAULT_FACE_MATCH_THRESHOLD
from database import get_db, get_setting

class FaceRecognizer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[FaceRecognizer] Initializing Deep Feature Extractor on {self.device}...")
        
        # Load lightweight deep feature extractor (MobileNetV3)
        base_model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        base_model.classifier = nn.Identity()
        self.embedder = base_model.to(self.device)
        self.embedder.eval()

        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Cache of enrolled targets: list of dicts {id, name, tag, embedding, photo_path}
        self.target_cache = []
        self.reload_targets()

    def reload_targets(self):
        """Reload active target persons from database into memory cache."""
        try:
            conn = get_db()
            rows = conn.execute('''
                SELECT id, name, tag, embedding, photo_path, is_active 
                FROM target_persons 
                WHERE is_active = 1 AND embedding IS NOT NULL
            ''').fetchall()
            conn.close()

            cache = []
            for r in rows:
                try:
                    emb = np.array(json.loads(r['embedding']), dtype=np.float32)
                    norm = np.linalg.norm(emb)
                    if norm > 0:
                        emb = emb / norm
                    cache.append({
                        "id": r['id'],
                        "name": r['name'],
                        "tag": r['tag'],
                        "embedding": emb,
                        "photo_path": r['photo_path']
                    })
                except Exception as e:
                    print(f"[FaceRecognizer] Error loading target {r['name']}: {e}")
            self.target_cache = cache
            print(f"[FaceRecognizer] Loaded {len(self.target_cache)} target persons into memory.")
        except Exception as e:
            print(f"[FaceRecognizer] Table not yet created or DB error: {e}")

    def extract_embedding_from_cv2(self, img_bgr):
        """
        Extract a 576-dimensional L2-normalized deep embedding vector from an image or crop.
        """
        if img_bgr is None or img_bgr.size == 0:
            return None

        # Convert BGR to RGB PIL Image
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.embedder(tensor).cpu().numpy().flatten().astype(np.float32)
        
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm
        return feat

    def match_face(self, person_or_face_crop, threshold=None):
        """
        Match a detected person/face crop against enrolled target persons.
        Returns: (is_target, target_name, tag, score, target_id)
        """
        if not self.target_cache:
            return False, "Unregistered", "General", 0.0, None

        if person_or_face_crop is None or person_or_face_crop.size == 0:
            return False, "Unregistered", "General", 0.0, None

        # Extract head/upper region if it is a full body person crop (upper 45%)
        h, w = person_or_face_crop.shape[:2]
        if h > w * 1.3:
            head_crop = person_or_face_crop[0:int(h * 0.5), :]
        else:
            head_crop = person_or_face_crop

        emb = self.extract_embedding_from_cv2(head_crop)
        if emb is None:
            return False, "Unregistered", "General", 0.0, None

        if threshold is None:
            try:
                threshold = float(get_setting('face_threshold', DEFAULT_FACE_MATCH_THRESHOLD))
            except Exception:
                threshold = DEFAULT_FACE_MATCH_THRESHOLD

        best_score = -1.0
        best_target = None

        for target in self.target_cache:
            target_emb = target['embedding']
            # Cosine similarity
            similarity = float(np.dot(emb, target_emb))
            if similarity > best_score:
                best_score = similarity
                best_target = target

        if best_target and best_score >= threshold:
            return True, best_target['name'], best_target['tag'], round(best_score, 3), best_target['id']
        
        return False, "Unregistered Person", "General", round(max(best_score, 0.0), 3), None

    def enroll_target_image(self, image_data, name, tag="Watchlist", notes=""):
        """
        Process uploaded photo, compute deep embedding, save face image, and store in DB.
        Returns: (success, message, target_id)
        """
        if isinstance(image_data, np.ndarray):
            img = image_data
        elif isinstance(image_data, (str, Path)):
            img = cv2.imread(str(image_data))
        else:
            nparr = np.frombuffer(image_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None or img.size == 0:
            return False, "Could not decode image file.", None

        # Center crop or use portrait
        h, w = img.shape[:2]
        if h > w:
            crop = img[0:int(w * 1.2), :]
        else:
            crop = img

        emb = self.extract_embedding_from_cv2(crop)
        if emb is None:
            return False, "Failed to compute facial feature vector.", None

        # Save face image to storage/targets/
        import uuid
        filename = f"target_{uuid.uuid4().hex[:8]}.jpg"
        photo_path = TARGETS_DIR / filename
        cv2.imwrite(str(photo_path), crop)

        # Insert to database
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO target_persons (name, tag, photo_path, embedding, is_active, notes)
            VALUES (?, ?, ?, ?, 1, ?)
        ''', (name, tag, str(photo_path.name), json.dumps(emb.tolist()), notes))
        target_id = cursor.lastrowid
        conn.commit()
        conn.close()

        # Reload cache
        self.reload_targets()
        return True, f"Target '{name}' enrolled successfully!", target_id
