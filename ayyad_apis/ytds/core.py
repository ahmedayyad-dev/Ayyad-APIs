"""
YouTube Video Downloader and Stream API (YTDS) wrapper.

This module provides an async interface to the YouTube Video Downloader and
Stream API hosted on RapidAPI (youtube-video-downloader-and-stream-api).
It exposes raw InnerTube video metadata, rich catalog search, and temporary
signed stream URLs that play directly in browsers, players, and download
managers without any RapidAPI headers.

Author: Ahmed Ayyad
"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

import aiohttp

from ..utils import (
    BaseRapidAPI,
    BaseResponse,
    InvalidInputError,
    RequestError,
    download_file as _download_file,
    with_retry,
)

logger = logging.getLogger(__name__)

_YOUTUBE_ID_PATTERN = re.compile(r"(?:v=|\/|youtu\.be\/|embed\/|shorts\/)([a-zA-Z0-9_-]{11})")

_FILE_FORMATS = ("mp4", "webm", "mp3", "m4a")


class YTDSError(RequestError):
    """Exception raised for YTDS API errors."""
    pass


def _format_duration(seconds: Optional[int]) -> str:
    """Format a duration in seconds as ``m:ss`` or ``h:mm:ss``."""
    if not seconds:
        return ""
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(total % 3600, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


# ==================== Data Models ====================


@dataclass
class YTDSThumbnail(BaseResponse):
    """A single thumbnail resolution."""

    url: str = ""
    width: Optional[int] = None
    height: Optional[int] = None


@dataclass
class YTDSStreamUrl(BaseResponse):
    """Temporary signed stream URL returned by ``/stream``.

    The URL needs no RapidAPI headers and can be handed directly to a
    browser, HTML5 player, mobile app, or download manager.
    """

    video_id: str = ""
    quality: str = ""
    file_format: str = ""
    stream_url: str = ""
    expires_at: int = 0
    expires_in_seconds: int = 0
    start_time: Optional[float] = None
    duration: Optional[float] = None
    status: str = ""
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def url(self) -> str:
        """Alias for :attr:`stream_url`."""
        return self.stream_url

    def __str__(self) -> str:
        return self.stream_url


@dataclass
class YTDSSearchResult(BaseResponse):
    """A video returned by ``/search``."""

    video_id: str = ""
    title: str = ""
    channel: str = ""
    channel_id: Optional[str] = None
    channel_url: Optional[str] = None
    channel_thumbnail: Optional[str] = None
    duration: str = ""
    duration_seconds: Optional[int] = None
    views: str = ""
    short_views: Optional[str] = None
    published_time: Optional[str] = None
    is_live: bool = False
    badges: List[str] = field(default_factory=list)
    description_snippet: Optional[str] = None
    thumbnail: Optional[str] = None
    thumbnails: List[YTDSThumbnail] = field(default_factory=list)
    accessibility_label: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)
    _api: Optional["YTDSAPI"] = field(default=None, repr=False)

    def __str__(self) -> str:
        return self.title

    async def get_stream_url(
        self,
        quality: str = "360p",
        file_format: str = "mp4",
        audio_quality: Optional[str] = None,
    ) -> YTDSStreamUrl:
        """Resolve a temporary signed stream URL for this video."""
        if not self._api:
            raise YTDSError("API instance not bound to this YTDSSearchResult object.")
        return await self._api.stream_url(
            self.video_id, quality=quality, file_format=file_format, audio_quality=audio_quality
        )

    async def download(
        self,
        file_path: Optional[Union[str, Path]] = None,
        quality: str = "360p",
        file_format: str = "mp4",
        audio_quality: Optional[str] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> str:
        """Download this video or audio directly to disk."""
        if not self._api:
            raise YTDSError("API instance not bound to this YTDSSearchResult object.")
        return await self._api.download(
            self.video_id,
            file_path=file_path,
            quality=quality,
            file_format=file_format,
            audio_quality=audio_quality,
            show_progress=show_progress,
            progress_callback=progress_callback,
            session=session,
        )


@dataclass
class YTDSSearchResponse(BaseResponse):
    """Response from ``/search``. Iterable and indexable over its results."""

    query: str = ""
    count: int = 0
    results: List[YTDSSearchResult] = field(default_factory=list)

    def __iter__(self) -> Iterator[YTDSSearchResult]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index: int) -> YTDSSearchResult:
        return self.results[index]


@dataclass
class YTDSVideoInfo(BaseResponse):
    """Video metadata returned by ``/info``.

    Convenience fields are parsed from the raw InnerTube player response;
    the complete unmodified response stays available in :attr:`raw`, and
    the format lists in :attr:`formats` / :attr:`adaptive_formats`.
    """

    id: str = ""
    title: str = ""
    duration: int = 0
    channel: str = ""
    channel_id: str = ""
    description: str = ""
    view_count: int = 0
    keywords: List[str] = field(default_factory=list)
    is_live: bool = False
    thumbnails: List[YTDSThumbnail] = field(default_factory=list)
    playability_status: str = ""
    formats: List[Dict[str, Any]] = field(default_factory=list)
    adaptive_formats: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)
    _api: Optional["YTDSAPI"] = field(default=None, repr=False)

    @property
    def duration_string(self) -> str:
        """Duration formatted as ``m:ss`` or ``h:mm:ss``."""
        return _format_duration(self.duration)

    @property
    def thumbnail(self) -> Optional[str]:
        """Highest-resolution thumbnail URL, if any."""
        if not self.thumbnails:
            return None
        return max(self.thumbnails, key=lambda t: (t.width or 0) * (t.height or 0)).url

    def __str__(self) -> str:
        return self.title

    async def get_stream_url(
        self,
        quality: str = "360p",
        file_format: str = "mp4",
        audio_quality: Optional[str] = None,
    ) -> YTDSStreamUrl:
        """Resolve a temporary signed stream URL for this video."""
        if not self._api:
            raise YTDSError("API instance not bound to this YTDSVideoInfo object.")
        return await self._api.stream_url(
            self.id, quality=quality, file_format=file_format, audio_quality=audio_quality
        )

    async def download(
        self,
        file_path: Optional[Union[str, Path]] = None,
        quality: str = "360p",
        file_format: str = "mp4",
        audio_quality: Optional[str] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> str:
        """Download this video or audio directly to disk."""
        if not self._api:
            raise YTDSError("API instance not bound to this YTDSVideoInfo object.")
        return await self._api.download(
            self.id,
            file_path=file_path,
            quality=quality,
            file_format=file_format,
            audio_quality=audio_quality,
            show_progress=show_progress,
            progress_callback=progress_callback,
            session=session,
        )


# ==================== API Client ====================


class YTDSAPI(BaseRapidAPI):
    """
    Async client for the YouTube Video Downloader and Stream API (YTDS).

    API Host: ``youtube-video-downloader-and-stream-api.p.rapidapi.com``

    Supports:
    - Raw InnerTube video metadata and formats (``get_info``)
    - YouTube catalog search (``search``)
    - Temporary signed stream URLs with quality merging and clipping
      (``stream_url``)
    - Direct media download (``download``)
    - One-line search-and-download shortcut (``quick_download``)

    Accepts bare 11-char video IDs or full YouTube URLs (``youtu.be``,
    ``youtube.com/watch?v=...``, ``shorts/...``) transparently.

    Quality expressions for ``stream_url`` support ``+`` to merge and ``-``
    to exclude: ``360p``, ``720p+256k``, ``1080p-audio``, ``audio``, ``256k``.

    Example:
        async with YTDSAPI(api_key="your_key") as api:
            info = await api.get_info("dQw4w9WgXcQ")
            print(info.title, info.duration_string)

            stream = await api.stream_url(info.id, quality="720p+256k")
            print(stream.url, stream.expires_in_seconds)

            await api.download(info.id, "rick.mp4", quality="720p+256k")
    """

    BASE_URL = "https://youtube-video-downloader-and-stream-api.p.rapidapi.com"
    DEFAULT_HOST = "youtube-video-downloader-and-stream-api.p.rapidapi.com"

    @staticmethod
    def _extract_video_id(video_id_or_url: str) -> str:
        """Extract 11-character YouTube video ID from a URL or raw ID string."""
        if not video_id_or_url or not str(video_id_or_url).strip():
            raise InvalidInputError("Video ID or URL cannot be empty.")

        val = str(video_id_or_url).strip()
        if len(val) == 11 and "/" not in val and "?" not in val:
            return val

        match = _YOUTUBE_ID_PATTERN.search(val)
        if match:
            return match.group(1)

        return val

    @staticmethod
    def _validate_file_format(file_format: str) -> str:
        fmt = (file_format or "").lower().strip()
        if fmt not in _FILE_FORMATS:
            raise InvalidInputError(
                f"file_format must be one of {', '.join(_FILE_FORMATS)}, got {file_format!r}"
            )
        return fmt

    @staticmethod
    def _parse_thumbnails(items: Any) -> List[YTDSThumbnail]:
        if not isinstance(items, list):
            return []
        return [
            YTDSThumbnail(
                url=str(t.get("url") or ""),
                width=t.get("width"),
                height=t.get("height"),
            )
            for t in items
            if isinstance(t, dict)
        ]

    def _parse_search_result(self, data: Dict[str, Any]) -> YTDSSearchResult:
        return YTDSSearchResult(
            video_id=str(data.get("video_id") or ""),
            title=data.get("title") or "",
            channel=data.get("channel") or "",
            channel_id=data.get("channel_id"),
            channel_url=data.get("channel_url"),
            channel_thumbnail=data.get("channel_thumbnail"),
            duration=data.get("duration") or "",
            duration_seconds=data.get("duration_seconds"),
            views=data.get("views") or "",
            short_views=data.get("short_views"),
            published_time=data.get("published_time"),
            is_live=bool(data.get("is_live")),
            badges=data.get("badges") or [],
            description_snippet=data.get("description_snippet"),
            thumbnail=data.get("thumbnail"),
            thumbnails=self._parse_thumbnails(data.get("thumbnails")),
            accessibility_label=data.get("accessibility_label"),
            raw=data,
            _api=self,
        )

    def _parse_video_info(self, data: Dict[str, Any]) -> YTDSVideoInfo:
        details = data.get("videoDetails") or {}
        streaming = data.get("streamingData") or {}
        playability = data.get("playabilityStatus") or {}
        thumb = (details.get("thumbnail") or {}).get("thumbnails")
        return YTDSVideoInfo(
            id=str(details.get("videoId") or ""),
            title=details.get("title") or "",
            duration=int(details.get("lengthSeconds") or 0),
            channel=details.get("author") or "",
            channel_id=details.get("channelId") or "",
            description=details.get("shortDescription") or "",
            view_count=int(details.get("viewCount") or 0),
            keywords=details.get("keywords") or [],
            is_live=bool(details.get("isLiveContent")),
            thumbnails=self._parse_thumbnails(thumb),
            playability_status=playability.get("status") or "",
            formats=streaming.get("formats") or [],
            adaptive_formats=streaming.get("adaptiveFormats") or [],
            raw=data,
            _api=self,
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def get_info(self, video_id_or_url: str) -> YTDSVideoInfo:
        """
        Fetch raw, unmodified YouTube video metadata and formats.

        Args:
            video_id_or_url: 11-character video ID or full YouTube URL.

        Returns:
            YTDSVideoInfo with parsed summary fields plus the complete raw
            InnerTube player response (``raw``, ``formats``,
            ``adaptive_formats``).

        Raises:
            InvalidInputError: If the video ID is empty.
            AuthenticationError: If the RapidAPI key is rejected.
            ClientError: On 4xx responses.
            RequestError: On network or server failures.
        """
        video_id = self._extract_video_id(video_id_or_url)
        data = await self._make_request("GET", "/info", params={"video_id": video_id})
        if not isinstance(data, dict):
            raise YTDSError("Unexpected response shape from /info", endpoint="/info")
        return self._parse_video_info(data)

    @with_retry(max_attempts=3, delay=1.0)
    async def search(self, query: str) -> YTDSSearchResponse:
        """
        Search the YouTube catalog.

        Args:
            query: Search text (artist, track name, topic, ...).

        Returns:
            YTDSSearchResponse with ``query``, ``count``, and rich video
            results. Iterable and indexable over the results.

        Raises:
            InvalidInputError: If the query is empty.
            AuthenticationError: If the RapidAPI key is rejected.
            ClientError: On 4xx responses.
            RequestError: On network or server failures.
        """
        q = (query or "").strip()
        if not q:
            raise InvalidInputError("Search query cannot be empty.")

        data = await self._make_request("GET", "/search", params={"q": q})
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise YTDSError("Unexpected response shape from /search", endpoint="/search")

        return YTDSSearchResponse(
            query=data.get("query") or q,
            count=int(data.get("count") or 0),
            results=[
                self._parse_search_result(item)
                for item in data["results"]
                if isinstance(item, dict)
            ],
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def stream_url(
        self,
        video_id_or_url: str,
        quality: str = "360p",
        file_format: str = "mp4",
        audio_quality: Optional[str] = None,
        start_time: Optional[Union[int, float, str]] = None,
        duration: Optional[Union[int, float, str]] = None,
    ) -> YTDSStreamUrl:
        """
        Generate a temporary signed stream URL for direct playback.

        The returned URL needs no RapidAPI headers and works in browsers,
        HTML5 players, mobile apps, and download managers.

        Args:
            video_id_or_url: 11-character video ID or full YouTube URL.
            quality: Quality expression; ``+`` merges, ``-`` excludes
                (e.g. ``360p``, ``720p+256k``, ``1080p-audio``, ``audio``,
                ``256k``). Default: ``360p``.
            file_format: Output container: ``mp4``, ``webm``, ``mp3``,
                ``m4a``. Default: ``mp4``.
            audio_quality: Optional audio bitrate to merge with video
                (e.g. ``128k``, ``256k``, ``320k``).
            start_time: Playback offset in seconds or ``HH:MM:SS``
                (VOD only).
            duration: Maximum playback duration in seconds or timestamp.

        Returns:
            YTDSStreamUrl with the signed URL and its expiration.

        Raises:
            InvalidInputError: If the video ID is empty or the format is
                unrecognized.
            AuthenticationError: If the RapidAPI key is rejected.
            ClientError: On 4xx responses.
            RequestError: On network or server failures.
        """
        video_id = self._extract_video_id(video_id_or_url)
        fmt = self._validate_file_format(file_format)

        params: Dict[str, Any] = {"video_id": video_id, "quality": quality, "file_format": fmt}
        if audio_quality is not None:
            params["audio_quality"] = audio_quality
        if start_time is not None:
            params["start_time"] = str(start_time)
        if duration is not None:
            params["duration"] = str(duration)

        data = await self._make_request("GET", "/stream", params=params)
        if not isinstance(data, dict) or "stream_url" not in data:
            raise YTDSError("Unexpected response shape from /stream", endpoint="/stream")

        return YTDSStreamUrl(
            video_id=str(data.get("video_id") or video_id),
            quality=data.get("quality") or quality,
            file_format=data.get("file_format") or fmt,
            stream_url=data["stream_url"],
            expires_at=int(data.get("expires_at") or 0),
            expires_in_seconds=int(data.get("expires_in_seconds") or 0),
            start_time=data.get("start_time"),
            duration=data.get("duration"),
            status=data.get("status") or "",
            raw=data,
        )

    async def download(
        self,
        video_id_or_url: str,
        file_path: Optional[Union[str, Path]] = None,
        quality: str = "360p",
        file_format: str = "mp4",
        audio_quality: Optional[str] = None,
        start_time: Optional[Union[int, float, str]] = None,
        duration: Optional[Union[int, float, str]] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> str:
        """
        Resolve a signed stream URL and download the media to disk.

        Args:
            video_id_or_url: 11-character video ID or full YouTube URL.
            file_path: Destination path. If None, defaults to
                ``yt_<video_id>.<file_format>``.
            quality: Quality expression (see :meth:`stream_url`).
            file_format: Output container: ``mp4``, ``webm``, ``mp3``, ``m4a``.
            audio_quality: Optional audio bitrate to merge with video.
            start_time: Playback offset in seconds or ``HH:MM:SS``.
            duration: Maximum playback duration in seconds or timestamp.
            show_progress: Whether to log download progress.
            progress_callback: Optional callback (bytes_downloaded, total_bytes).
            session: Optional aiohttp ClientSession.

        Returns:
            Path string to the saved file.
        """
        video_id = self._extract_video_id(video_id_or_url)
        fmt = self._validate_file_format(file_format)
        stream = await self.stream_url(
            video_id,
            quality=quality,
            file_format=fmt,
            audio_quality=audio_quality,
            start_time=start_time,
            duration=duration,
        )
        return await _download_file(
            stream.stream_url,
            output_path=file_path,
            default_filename=f"yt_{video_id}",
            default_ext=f".{fmt}",
            show_progress=show_progress,
            progress_callback=progress_callback,
            session=session or self._session,
        )

    async def quick_download(
        self,
        query_or_url: str,
        output_path: Optional[Union[str, Path]] = None,
        quality: str = "360p",
        file_format: str = "mp4",
        audio_quality: Optional[str] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """
        One-liner search and download helper.

        If a URL or video ID is provided, downloads it directly. If a text
        query is provided, searches YouTube and downloads the top match.

        Args:
            query_or_url: Video URL, video ID, or search query text.
            output_path: Optional output file destination.
            quality: Quality expression (see :meth:`stream_url`).
            file_format: Output container: ``mp4``, ``webm``, ``mp3``, ``m4a``.
            audio_quality: Optional audio bitrate to merge with video.
            show_progress: Whether to log download progress.
            progress_callback: Optional progress callback.

        Returns:
            Path string to the saved file.
        """
        target = (query_or_url or "").strip()
        if not target:
            raise InvalidInputError("query_or_url cannot be empty.")

        if target.startswith(("http://", "https://")) or (len(target) == 11 and " " not in target):
            video_id = target
        else:
            results = await self.search(target)
            if not results:
                raise InvalidInputError(f"No YouTube videos found matching: {target!r}")
            video_id = results[0].video_id

        return await self.download(
            video_id,
            file_path=output_path,
            quality=quality,
            file_format=file_format,
            audio_quality=audio_quality,
            show_progress=show_progress,
            progress_callback=progress_callback,
        )
