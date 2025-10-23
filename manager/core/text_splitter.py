"""
Text Splitter module for intelligent document chunking
Supports title-based chunking to maintain context
"""

import re
from typing import List, Dict, Optional
import yaml


class SmartTextSplitter:
    """
    Smart text splitter that chunks text based on titles and semantic boundaries
    Maintains context and coherence within chunks
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
        title_patterns: Optional[List[str]] = None,
    ):
        """
        Initialize text splitter

        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to split on, in order of preference
            title_patterns: Regex patterns to identify titles/headers
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if separators is None:
            self.separators = ["\\n\\n", "\\n", ".", "!", "?", ",", " ", ""]
        else:
            self.separators = separators

        if title_patterns is None:
            # Common Vietnamese title patterns
            self.title_patterns = [
                r"^[IVX]+\\.\s+.*$",  # Roman numerals: I. Title, II. Title
                r"^\\d+\\.\s+.*$",  # Numbers: 1. Title, 2. Title
                r"^\\d+\\.\\d+\\.\s+.*$",  # Sub-numbers: 1.1. Title, 1.2. Title
                r"^[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ][A-ZÀ-Ỹa-zà-ỹ\\s]+:$",  # All caps title with colon
                r"^[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]{2,}[A-ZÀ-Ỹa-zà-ỹ\\s]*$",  # All caps titles
                r"^Chương\\s+\\d+.*$",  # Vietnamese chapters: Chương 1, Chương 2
                r"^Phần\\s+\\d+.*$",  # Vietnamese parts: Phần 1, Phần 2
                r"^Mục\\s+\\d+.*$",  # Vietnamese sections: Mục 1, Mục 2
            ]
        else:
            self.title_patterns = title_patterns

        # Compile regex patterns
        self.compiled_patterns = [
            re.compile(pattern, re.MULTILINE) for pattern in self.title_patterns
        ]

    def identify_titles(self, text: str) -> List[Dict]:
        """
        Identify titles/headers in text using regex patterns

        Args:
            text: Input text

        Returns:
            List of title information with positions
        """
        titles = []
        lines = text.split("\\n")

        for line_idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            for pattern_idx, pattern in enumerate(self.compiled_patterns):
                if pattern.match(line):
                    titles.append(
                        {
                            "text": line,
                            "line_number": line_idx,
                            "pattern_index": pattern_idx,
                            "start_char": sum(
                                len(lines[i]) + 1 for i in range(line_idx)
                            ),
                            "level": self._determine_title_level(line, pattern_idx),
                        }
                    )
                    break

        return titles

    def _determine_title_level(self, title_text: str, pattern_index: int) -> int:
        """
        Determine hierarchical level of title

        Args:
            title_text: Title text
            pattern_index: Index of matched pattern

        Returns:
            Title level (1 = highest, 6 = lowest)
        """
        # Simple heuristic based on pattern type and content
        if pattern_index == 0:  # Roman numerals
            return 1
        elif pattern_index == 1:  # Numbers
            return 2
        elif pattern_index == 2:  # Sub-numbers
            return 3
        elif pattern_index in [5, 6, 7]:  # Vietnamese chapters, parts, sections
            if "chương" in title_text.lower():
                return 1
            elif "phần" in title_text.lower():
                return 2
            elif "mục" in title_text.lower():
                return 3

        return 4  # Default level

    def split_by_titles(self, text: str) -> List[Dict]:
        """
        Split text into sections based on identified titles

        Args:
            text: Input text

        Returns:
            List of sections with metadata
        """
        titles = self.identify_titles(text)

        if not titles:
            # No titles found, use regular splitting
            return self._split_by_separators(text)

        sections = []
        text_lines = text.split("\\n")

        for i, title in enumerate(titles):
            start_line = title["line_number"]

            # Determine end line for this section
            if i + 1 < len(titles):
                end_line = titles[i + 1]["line_number"]
            else:
                end_line = len(text_lines)

            # Extract section content
            section_lines = text_lines[start_line:end_line]
            section_text = "\\n".join(section_lines).strip()

            if section_text:
                sections.append(
                    {
                        "title": title["text"],
                        "content": section_text,
                        "level": title["level"],
                        "start_line": start_line,
                        "end_line": end_line,
                        "char_count": len(section_text),
                    }
                )

        return sections

    def _split_by_separators(self, text: str) -> List[Dict]:
        """
        Split text using separators when no titles are found

        Args:
            text: Input text

        Returns:
            List of chunks
        """
        chunks = []
        current_chunk = ""

        # Try each separator in order
        for separator in self.separators:
            if separator in text:
                parts = text.split(separator)
                break
        else:
            # No separator found, use the whole text
            parts = [text]

        for part in parts:
            part = part.strip()
            if not part:
                continue

            # Check if adding this part would exceed chunk size
            if len(current_chunk) + len(part) + 1 > self.chunk_size:
                if current_chunk:
                    chunks.append(
                        {
                            "title": None,
                            "content": current_chunk.strip(),
                            "level": 0,
                            "char_count": len(current_chunk.strip()),
                        }
                    )

                    # Start new chunk with overlap
                    if self.chunk_overlap > 0:
                        overlap_text = current_chunk[-self.chunk_overlap :].strip()
                        current_chunk = (
                            overlap_text + " " + part if overlap_text else part
                        )
                    else:
                        current_chunk = part
                else:
                    current_chunk = part
            else:
                if current_chunk:
                    current_chunk += " " + part
                else:
                    current_chunk = part

        # Add final chunk
        if current_chunk.strip():
            chunks.append(
                {
                    "title": None,
                    "content": current_chunk.strip(),
                    "level": 0,
                    "char_count": len(current_chunk.strip()),
                }
            )

        return chunks

    def split_long_sections(self, sections: List[Dict]) -> List[Dict]:
        """
        Split sections that are too long into smaller chunks

        Args:
            sections: List of sections from title-based splitting

        Returns:
            List of properly sized chunks
        """
        final_chunks = []

        for section in sections:
            if section["char_count"] <= self.chunk_size:
                final_chunks.append(section)
            else:
                # Split long section into smaller chunks
                content = section["content"]
                title = section["title"]
                level = section["level"]

                # Use separator-based splitting for long sections
                sub_chunks = self._split_by_separators(content)

                for i, sub_chunk in enumerate(sub_chunks):
                    # Maintain title context in sub-chunks
                    if title and i == 0:
                        # First chunk keeps the original title
                        sub_chunk["title"] = title
                        sub_chunk["level"] = level
                    else:
                        # Subsequent chunks get modified title
                        sub_chunk["title"] = f"{title} (tiếp)" if title else None
                        sub_chunk["level"] = level

                final_chunks.extend(sub_chunks)

        return final_chunks

    def split_text(
        self, text: str, source_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Main method to split text into chunks

        Args:
            text: Input text to split
            source_metadata: Optional metadata about the source document

        Returns:
            List of text chunks with metadata
        """
        if not text or not text.strip():
            return []

        # Clean text
        text = self._clean_text(text)

        # Split by titles first
        sections = self.split_by_titles(text)

        # Handle long sections
        final_chunks = self.split_long_sections(sections)

        # Add metadata to chunks
        for i, chunk in enumerate(final_chunks):
            chunk.update(
                {
                    "chunk_id": i,
                    "source_metadata": source_metadata or {},
                    "chunk_size": len(chunk["content"]),
                    "has_title": chunk["title"] is not None,
                }
            )

        return final_chunks

    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r"\\n\\s*\\n", "\\n\\n", text)
        text = re.sub(r"[ \\t]+", " ", text)

        # Remove trailing whitespace from lines
        lines = [line.rstrip() for line in text.split("\\n")]
        text = "\\n".join(lines)

        return text.strip()

    def get_chunk_statistics(self, chunks: List[Dict]) -> Dict:
        """
        Get statistics about the chunks

        Args:
            chunks: List of chunks

        Returns:
            Statistics dictionary
        """
        if not chunks:
            return {}

        chunk_sizes = [chunk["chunk_size"] for chunk in chunks]
        title_chunks = sum(1 for chunk in chunks if chunk["has_title"])

        return {
            "total_chunks": len(chunks),
            "chunks_with_titles": title_chunks,
            "chunks_without_titles": len(chunks) - title_chunks,
            "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes),
            "total_characters": sum(chunk_sizes),
        }


def load_config_and_create_splitter(
    config_path: str = "config.yaml",
) -> SmartTextSplitter:
    """
    Load configuration and create text splitter instance

    Args:
        config_path: Path to configuration file

    Returns:
        Configured SmartTextSplitter instance
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        text_config = config.get("text_splitter", {})

        return SmartTextSplitter(
            chunk_size=text_config.get("chunk_size", 1000),
            chunk_overlap=text_config.get("chunk_overlap", 200),
            separators=text_config.get("separators", None),
        )
    except Exception:
        # Return default configuration if config file not found
        return SmartTextSplitter()
