\# AMIS — Academic Document Extraction Module



\## Project Overview



This module is part of our Final Year Project, \*\*AMIS (Academia Management Intelligent System)\*\*.



The Document Extraction module uses \*\*Computer Vision and Optical Character Recognition (OCR)\*\* to automatically extract academic information from student marksheets.



The system supports Matriculation and Intermediate marksheets uploaded as images or PDFs.



\## Main Features



\- Upload academic marksheets in JPG, JPEG, PNG, or PDF format.

\- Improve document image quality using OpenCV.

\- Detect and correct small document rotations.

\- Extract printed text using Tesseract OCR.

\- Support optional PaddleOCR-based document layout and table recognition.

\- Detect marksheet tables and extract obtained and total marks.

\- Extract student names, roll numbers, registration numbers, examination boards, and years.

\- Allow users to review and correct extracted information.

\- Store confirmed records for academic eligibility assessment.



\## Computer Vision Techniques Used



| Technique | Purpose |

|---|---|

| Grayscale Conversion | Converts colored images into grayscale for easier processing. |

| Image Resizing | Enlarges smaller documents to improve text readability. |

| Canny Edge Detection | Detects important image edges and lines. |

| Hough Line Transform | Identifies lines for skew correction and table detection. |

| Deskewing | Straightens slightly tilted document images. |

| Non-local Means Denoising | Reduces unwanted image noise. |

| CLAHE | Improves local image contrast. |

| Thresholding | Separates dark text and table lines from the background. |

| Morphological Operations | Helps identify horizontal and vertical table lines. |

| Contour Detection | Locates potential marksheet table regions. |

| OCR | Converts text in images into machine-readable text. |



\## Technologies Used



\- Python

\- OpenCV

\- NumPy

\- Tesseract OCR

\- PaddleOCR / PP-StructureV3 (optional)

\- PyMuPDF

\- Pillow

\- Streamlit

\- MySQL



\## Important Project Files



| File | Description |

|---|---|

| `image\_preprocessing.py` | Loads documents, improves image quality, and performs skew correction. |

| `document\_layout.py` | Performs OCR and supports document layout recognition. |

| `ocr\_extraction.py` | Extracts academic fields and recognizes marks tables. |

| `admission\_ui.py` | Provides the Streamlit upload and review interface. |

| `admission\_db.py` | Stores academic documents and extraction records. |

| `eligibility\_assessment.py` | Checks academic eligibility using extracted and confirmed information. |



\## Document Extraction Workflow



1\. Student uploads an academic marksheet.

2\. The image is loaded and preprocessed.

3\. OpenCV improves image quality and detects important structures.

4\. Tesseract OCR recognizes text and text positions.

5\. The system uses additional image processing and optional layout recognition for marks tables.

6\. Student information and marks are extracted.

7\. The extracted information is checked and displayed for review.

8\. Confirmed information is saved for eligibility assessment.



\## Main Entry Point



The main extraction function is:



`analyze\_document(filename, data, doc\_type)`



It is implemented in `ocr\_extraction.py` and coordinates the document-extraction workflow.



\## Integration with AMIS



The module is designed to integrate with the larger AMIS Final Year Project, which includes academic eligibility assessment and Computer-Based Test (CBT) generation and evaluation.



This repository folder focuses on the \*\*Document Extraction Computer Vision contribution\*\*.



\*\*Note:\*\* The complete Streamlit application requires additional AMIS integration modules and a configured MySQL database. The submitted files are not intended to be a fully standalone deployment.



\## Limitations



\- Very blurry or cropped marksheets may produce incorrect OCR results.

\- Some complex document layouts may require manual review.

\- PaddleOCR functionality depends on local configuration and availability.

\- The system does not currently verify document authenticity or detect forgery.

\- Extracted information should be reviewed before final confirmation.



\## Project Type



Computer Vision Course Project — Component of AMIS Final Year Project.

