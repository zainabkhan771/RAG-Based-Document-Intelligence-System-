import pdfplumber
import os
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_pages_from_pdf(pdf_file) -> List[Dict[str, Any]]:
    """
    Extracts text page-by-page from a PDF file-like object.
    Each page is returned as a dictionary containing its raw text and page number.
    """
    pages = []
    try:
        with pdfplumber.open(pdf_file) as pdf:
            total_pages = len(pdf.pages)
            for idx, page in enumerate(pdf.pages):
                text = page.extract_text()
                page_num = idx + 1
                if text and text.strip():
                    pages.append({
                        "content": text.strip(),
                        "page_number": page_num
                    })
    except Exception as e:
        raise ValueError(f"Failed to parse PDF file: {str(e)}")
        
    if not pages:
        raise ValueError("The PDF file contains no readable text pages.")
        
    return pages

def chunk_pages(pages: List[Dict[str, Any]], filename: str, chunk_size: int = 2000, chunk_overlap: int = 200) -> List[Dict[str, Any]]:
    """
    Splits page contents into smaller chunks using RecursiveCharacterTextSplitter.
    Preserves metadata including source filename, page number, and a unique chunk identifier.
    Approx. 2000 characters is roughly 500 tokens (assuming ~4 characters per token).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = []
    for page in pages:
        page_content = page["content"]
        page_num = page["page_number"]
        
        # Split text within the page to ensure citations are mapping directly to the exact page number
        page_splits = splitter.split_text(page_content)
        
        for idx, split in enumerate(page_splits):
            chunk_id = f"{filename}_p{page_num}_c{idx}"
            chunks.append({
                "id": chunk_id,
                "content": split,
                "metadata": {
                    "source": filename,
                    "page": page_num,
                    "chunk_id": chunk_id
                }
            })
            
    return chunks
