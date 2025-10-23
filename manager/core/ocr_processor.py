"""
OCR Processor module using PaddleOCR
Supports Vietnamese text recognition from images and PDFs
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Union
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


class OCRProcessor:
    """OCR processor using PaddleOCR for Vietnamese text extraction"""

    def __init__(
        self,
        use_angle_cls: bool = True,
        use_space_char: bool = True,
        lang: str = "vi",
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        cls_model_dir: Optional[str] = None,
        use_gpu: bool = False,
    ):
        """
        Initialize OCR processor

        Args:
            use_angle_cls: Whether to use angle classification
            use_space_char: Whether to use space character recognition
            lang: Language code (vi for Vietnamese)
            det_model_dir: Detection model directory path
            rec_model_dir: Recognition model directory path
            cls_model_dir: Classification model directory path
            use_gpu: Whether to use GPU acceleration
        """
        self.use_angle_cls = use_angle_cls
        self.use_space_char = use_space_char
        self.lang = lang
        self.use_gpu = use_gpu

        # Initialize PaddleOCR
        try:
            self.ocr = PaddleOCR(
                use_angle_cls=use_angle_cls,
                lang=lang,
                use_space_char=use_space_char,
                det_model_dir=det_model_dir,
                rec_model_dir=rec_model_dir,
                cls_model_dir=cls_model_dir,
                use_gpu=use_gpu,
                show_log=False,
            )
            logger.info(f"OCR processor initialized with language: {lang}")
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {e}")
            raise

    def extract_text_from_image(self, image_path: Union[str, Path]) -> Dict:
        """
        Extract text from a single image

        Args:
            image_path: Path to image file

        Returns:
            Dict containing extracted text and metadata
        """
        try:
            image_path = str(image_path)
            logger.info(f"Processing image: {image_path}")

            # Read image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            # Perform OCR
            results = self.ocr.ocr(image, cls=self.use_angle_cls)

            # Extract text and organize results
            extracted_data = {
                "file_path": image_path,
                "file_name": Path(image_path).name,
                "text_blocks": [],
                "full_text": "",
                "confidence_scores": [],
            }

            if results and results[0]:
                for line in results[0]:
                    if line:
                        text_box = line[0]  # Bounding box coordinates
                        text_info = line[1]  # (text, confidence)
                        text = text_info[0]
                        confidence = text_info[1]

                        extracted_data["text_blocks"].append(
                            {"text": text, "confidence": confidence, "bbox": text_box}
                        )

                        extracted_data["confidence_scores"].append(confidence)

                # Combine all text
                extracted_data["full_text"] = "\\n".join(
                    [block["text"] for block in extracted_data["text_blocks"]]
                )

                # Calculate average confidence
                if extracted_data["confidence_scores"]:
                    extracted_data["avg_confidence"] = np.mean(
                        extracted_data["confidence_scores"]
                    )
                else:
                    extracted_data["avg_confidence"] = 0.0

            logger.info(
                f"Extracted {len(extracted_data['text_blocks'])} text blocks from {image_path}"
            )
            return extracted_data

        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return {
                "file_path": str(image_path),
                "file_name": Path(image_path).name,
                "text_blocks": [],
                "full_text": "",
                "confidence_scores": [],
                "avg_confidence": 0.0,
                "error": str(e),
            }

    def extract_text_from_pdf(self, pdf_path: Union[str, Path]) -> Dict:
        """
        Extract text from PDF by converting pages to images and applying OCR

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dict containing extracted text from all pages
        """
        try:
            pdf_path = str(pdf_path)
            logger.info(f"Processing PDF: {pdf_path}")

            # Open PDF
            pdf_document = fitz.open(pdf_path)

            extracted_data = {
                "file_path": pdf_path,
                "file_name": Path(pdf_path).name,
                "pages": [],
                "full_text": "",
                "total_pages": len(pdf_document),
            }

            all_confidence_scores = []

            # Process each page
            for page_num in range(len(pdf_document)):
                logger.info(f"Processing page {page_num + 1}/{len(pdf_document)}")

                page = pdf_document[page_num]

                # Convert page to image
                mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")

                # Convert to numpy array for OpenCV
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                # Perform OCR on page
                results = self.ocr.ocr(image, cls=self.use_angle_cls)

                page_data = {
                    "page_number": page_num + 1,
                    "text_blocks": [],
                    "page_text": "",
                    "confidence_scores": [],
                }

                if results and results[0]:
                    for line in results[0]:
                        if line:
                            text_box = line[0]
                            text_info = line[1]
                            text = text_info[0]
                            confidence = text_info[1]

                            page_data["text_blocks"].append(
                                {
                                    "text": text,
                                    "confidence": confidence,
                                    "bbox": text_box,
                                }
                            )

                            page_data["confidence_scores"].append(confidence)
                            all_confidence_scores.append(confidence)

                    # Combine text for this page
                    page_data["page_text"] = "\\n".join(
                        [block["text"] for block in page_data["text_blocks"]]
                    )

                extracted_data["pages"].append(page_data)

            # Combine all pages text
            extracted_data["full_text"] = "\\n\\n".join(
                [
                    page["page_text"]
                    for page in extracted_data["pages"]
                    if page["page_text"]
                ]
            )

            # Calculate overall confidence
            if all_confidence_scores:
                extracted_data["avg_confidence"] = np.mean(all_confidence_scores)
            else:
                extracted_data["avg_confidence"] = 0.0

            pdf_document.close()

            total_blocks = sum(
                len(page["text_blocks"]) for page in extracted_data["pages"]
            )
            logger.info(
                f"Extracted {total_blocks} text blocks from {len(pdf_document)} pages"
            )

            return extracted_data

        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            return {
                "file_path": str(pdf_path),
                "file_name": Path(pdf_path).name,
                "pages": [],
                "full_text": "",
                "total_pages": 0,
                "avg_confidence": 0.0,
                "error": str(e),
            }

    def process_file(self, file_path: Union[str, Path]) -> Dict:
        """
        Process a single file (image or PDF)

        Args:
            file_path: Path to file

        Returns:
            Dict containing extracted text and metadata
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_ext = file_path.suffix.lower()

        if file_ext == ".pdf":
            return self.extract_text_from_pdf(file_path)
        elif file_ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]:
            return self.extract_text_from_image(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")

    def process_directory(
        self,
        directory_path: Union[str, Path],
        supported_formats: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Process all supported files in a directory

        Args:
            directory_path: Path to directory containing files
            supported_formats: List of supported file extensions

        Returns:
            List of extraction results for each file
        """
        if supported_formats is None:
            supported_formats = [
                ".pdf",
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tiff",
                ".webp",
            ]

        directory_path = Path(directory_path)

        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        # Find all supported files
        files_to_process = []
        for ext in supported_formats:
            files_to_process.extend(directory_path.glob(f"*{ext}"))
            files_to_process.extend(directory_path.glob(f"*{ext.upper()}"))

        logger.info(
            f"Found {len(files_to_process)} files to process in {directory_path}"
        )

        results = []
        for file_path in files_to_process:
            try:
                result = self.process_file(file_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
                results.append(
                    {
                        "file_path": str(file_path),
                        "file_name": file_path.name,
                        "error": str(e),
                    }
                )

        return results

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image to improve OCR accuracy

        Args:
            image: Input image as numpy array

        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray)

        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        return thresh
