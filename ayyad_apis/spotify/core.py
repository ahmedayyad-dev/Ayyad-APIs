"""
Spotify Stream API wrapper.

This module provides an async interface to the Spotify Stream API hosted on
RapidAPI (spotify-stream-api.p.rapidapi.com). It covers catalog search,
track/album/artist/playlist/show/episode metadata, recommendations, and
time-limited direct stream URLs that play without any RapidAPI headers.

Author: Ahmed Ayyad
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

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

_SPOTIFY_ID_PATTERN = re.compile(
    r"(?:spotify:(?P<kind_uri>track|album|artist|playlist|show|episode):"
    r"|open\.spotify\.com/(?:intl-[a-zA-Z-]+/)?(?P<kind_url>track|album|artist|playlist|show|episode)/)"
    r"(?P<id>[A-Za-z0-9]{22})"
)

_KINDS = ("track", "album", "artist", "playlist", "show", "episode")


class SpotifyError(RequestError):
    """Exception raised for Spotify Stream API errors."""
    pass


def _format_duration_ms(duration_ms: Optional[int]) -> str:
    """Format a duration in milliseconds as ``m:ss`` or ``h:mm:ss``."""
    if not duration_ms:
        return ""
    total = int(duration_ms) // 1000
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _stream_extension(stream_format: Optional[str]) -> str:
    """Map a Spotify stream format name to a file extension."""
    fmt = (stream_format or "").upper()
    if fmt.startswith("OGG_VORBIS"):
        return ".ogg"
    if fmt.startswith("AAC"):
        return ".m4a"
    return ".bin"


# ==================== Data Models ====================


@dataclass
class SpotifyImage(BaseResponse):
    """An artwork image at one resolution."""

    url: str = ""
    width: Optional[int] = None
    height: Optional[int] = None


@dataclass
class SpotifyEntityRef(BaseResponse):
    """A lightweight reference to a Spotify entity (search results)."""

    id: Optional[str] = None
    type: Optional[str] = None
    uri: Optional[str] = None
    spotify_url: Optional[str] = None
    name: Optional[str] = None


@dataclass
class SpotifyArtist(BaseResponse):
    """Artist summary as embedded in tracks, albums, and search results."""

    id: str = ""
    type: str = ""
    uri: str = ""
    spotify_url: str = ""
    name: str = ""


@dataclass
class SpotifyArtistDetail(SpotifyArtist):
    """Full artist metadata returned by ``/artist/{id}``."""

    popularity: Optional[int] = None
    genres: List[str] = field(default_factory=list)
    images: List[SpotifyImage] = field(default_factory=list)
    biography: List[str] = field(default_factory=list)


@dataclass
class SpotifyCopyright(BaseResponse):
    """A copyright entry on an album."""

    type: Optional[str] = None
    text: Optional[str] = None


@dataclass
class SpotifyAlbum(BaseResponse):
    """Album metadata (summary, list item, or full detail)."""

    id: str = ""
    type: str = ""
    uri: str = ""
    spotify_url: str = ""
    name: str = ""
    album_type: Optional[str] = None
    release_date: Optional[str] = None
    artists: List[SpotifyArtist] = field(default_factory=list)
    images: List[SpotifyImage] = field(default_factory=list)
    available: Optional[bool] = None
    popularity: Optional[int] = None
    label: Optional[str] = None
    total_tracks: Optional[int] = None
    copyrights: List[SpotifyCopyright] = field(default_factory=list)

    @property
    def image_url(self) -> Optional[str]:
        """Largest artwork URL, if any."""
        if not self.images:
            return None
        return max(self.images, key=lambda i: (i.width or 0) * (i.height or 0)).url

    def __str__(self) -> str:
        return self.name


@dataclass
class SpotifyTrackStream(BaseResponse):
    """One playable audio format of a track with its own stream URL."""

    format: str = ""
    quality: str = ""
    url: str = ""

    def __str__(self) -> str:
        return self.url


@dataclass
class SpotifyTrack(BaseResponse):
    """Track metadata (list item or full detail with stream URLs)."""

    id: str = ""
    type: str = ""
    uri: str = ""
    spotify_url: str = ""
    name: str = ""
    popularity: Optional[int] = None
    artists: List[SpotifyArtist] = field(default_factory=list)
    album: Optional[SpotifyAlbum] = None
    images: List[SpotifyImage] = field(default_factory=list)
    duration_ms: Optional[int] = None
    track_number: Optional[int] = None
    disc_number: Optional[int] = None
    explicit: bool = False
    has_lyrics: Optional[bool] = None
    external_ids: Dict[str, Any] = field(default_factory=dict)
    available: Optional[bool] = None
    added_at: Optional[int] = None
    stream_url: Optional[str] = None
    streams: List[SpotifyTrackStream] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)
    _api: Optional["SpotifyStreamAPI"] = field(default=None, repr=False)

    @property
    def duration_string(self) -> str:
        """Duration formatted as ``m:ss`` or ``h:mm:ss``."""
        return _format_duration_ms(self.duration_ms)

    @property
    def artist_names(self) -> str:
        """Comma-joined artist names."""
        return ", ".join(a.name for a in self.artists if a.name)

    def __str__(self) -> str:
        if self.artist_names:
            return f"{self.artist_names} - {self.name}"
        return self.name

    @property
    def image_url(self) -> Optional[str]:
        """Largest artwork URL, if any."""
        if not self.images:
            return None
        return max(self.images, key=lambda i: (i.width or 0) * (i.height or 0)).url

    def stream_for(self, format: str) -> SpotifyTrackStream:
        """
        Pick a stream by format name (case-insensitive).

        Args:
            format: Format name such as ``OGG_VORBIS_320``, ``OGG_VORBIS_160``,
                ``OGG_VORBIS_96``, or ``AAC_24``.

        Raises:
            InvalidInputError: If the track has no stream in that format.
        """
        wanted = (format or "").upper().strip()
        for stream in self.streams:
            if stream.format.upper() == wanted:
                return stream
        available = ", ".join(s.format for s in self.streams) or "none"
        raise InvalidInputError(
            f"No stream in format {format!r} for track {self.id}. Available: {available}"
        )

    async def download(
        self,
        file_path: Optional[Union[str, Path]] = None,
        format: Optional[str] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> str:
        """
        Download this track's audio to disk.

        Args:
            file_path: Destination path. If None, defaults to
                ``spotify_<track_id>.<ext>``.
            format: Optional stream format (e.g. ``OGG_VORBIS_320``).
                Defaults to the primary stream (``stream_url``).
            show_progress: Whether to log download progress.
            progress_callback: Optional callback (bytes_downloaded, total_bytes).
            session: Optional aiohttp ClientSession.

        Returns:
            Path string to the saved file.
        """
        if not self._api:
            raise SpotifyError("API instance not bound to this SpotifyTrack object.")

        if format is not None:
            stream = self.stream_for(format)
            url, ext = stream.url, _stream_extension(stream.format)
        else:
            url = self.stream_url or (self.streams[0].url if self.streams else None)
            fmt = self.streams[0].format if self.streams else "OGG_VORBIS_160"
            ext = _stream_extension(fmt)

        if not url:
            raise SpotifyError(f"No stream URL available for track {self.id}.")

        return await _download_file(
            url,
            output_path=file_path,
            default_filename=f"spotify_{self.id}",
            default_ext=ext,
            show_progress=show_progress,
            progress_callback=progress_callback,
            session=session or self._api._session,
        )


@dataclass
class SpotifyPlaylist(BaseResponse):
    """Playlist metadata returned by ``/playlist/{id}``."""

    id: str = ""
    type: str = ""
    uri: str = ""
    spotify_url: str = ""
    name: str = ""
    description: Optional[str] = None
    images: List[SpotifyImage] = field(default_factory=list)
    owner_id: Optional[str] = None
    total_tracks: Optional[int] = None
    collaborative: bool = False


@dataclass
class SpotifyShow(BaseResponse):
    """Podcast show metadata (full detail or embedded reference)."""

    id: str = ""
    type: str = ""
    uri: str = ""
    spotify_url: str = ""
    name: str = ""
    description: Optional[str] = None
    publisher: Optional[str] = None
    language: Optional[str] = None
    explicit: bool = False
    images: List[SpotifyImage] = field(default_factory=list)


@dataclass
class SpotifyEpisode(BaseResponse):
    """Podcast episode metadata returned by ``/episode/{id}``."""

    id: str = ""
    type: str = ""
    uri: str = ""
    spotify_url: str = ""
    name: str = ""
    description: Optional[str] = None
    duration_ms: Optional[int] = None
    publish_date: Optional[str] = None
    language: Optional[str] = None
    explicit: bool = False
    images: List[SpotifyImage] = field(default_factory=list)
    show: Optional[SpotifyShow] = None
    added_at: Optional[int] = None
    external_url: Optional[str] = None
    available: Optional[bool] = None
    stream_url: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)
    _api: Optional["SpotifyStreamAPI"] = field(default=None, repr=False)

    @property
    def duration_string(self) -> str:
        """Duration formatted as ``m:ss`` or ``h:mm:ss``."""
        return _format_duration_ms(self.duration_ms)

    def __str__(self) -> str:
        if self.show and self.show.name:
            return f"{self.show.name}: {self.name}"
        return self.name

    async def download(
        self,
        file_path: Optional[Union[str, Path]] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> str:
        """Download this episode's audio (MP3) to disk."""
        if not self._api:
            raise SpotifyError("API instance not bound to this SpotifyEpisode object.")
        if not self.stream_url:
            raise SpotifyError(f"No stream URL available for episode {self.id}.")
        return await _download_file(
            self.stream_url,
            output_path=file_path,
            default_filename=f"spotify_{self.id}",
            default_ext=".mp3",
            show_progress=show_progress,
            progress_callback=progress_callback,
            session=session or self._api._session,
        )


@dataclass
class _SpotifyPage(BaseResponse):
    """Shared pagination envelope for list endpoints."""

    items: List[Any] = field(default_factory=list)
    total: int = 0
    offset: int = 0
    limit: int = 0
    next_offset: Optional[int] = None

    def __iter__(self) -> Iterator[Any]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Any:
        return self.items[index]

    @property
    def has_more(self) -> bool:
        """Whether another page is available."""
        return self.next_offset is not None


@dataclass
class SpotifyAlbumPage(_SpotifyPage):
    """A page of albums (album tracks use :class:`SpotifyTrackPage`)."""

    items: List[SpotifyAlbum] = field(default_factory=list)


@dataclass
class SpotifyTrackPage(_SpotifyPage):
    """A page of tracks (album or playlist tracks)."""

    items: List[SpotifyTrack] = field(default_factory=list)


@dataclass
class SpotifyEpisodePage(_SpotifyPage):
    """A page of podcast episodes."""

    items: List[SpotifyEpisode] = field(default_factory=list)


@dataclass
class SpotifyTopTracks(BaseResponse):
    """Response from ``/artist/{id}/top-tracks``."""

    items: List[SpotifyTrack] = field(default_factory=list)
    total: int = 0
    countries: List[str] = field(default_factory=list)

    def __iter__(self) -> Iterator[SpotifyTrack]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> SpotifyTrack:
        return self.items[index]


@dataclass
class SpotifyRecommendations(BaseResponse):
    """Response from ``/recommendations/{track_id}``."""

    seed: str = ""
    playlists: List[SpotifyPlaylist] = field(default_factory=list)
    total: int = 0


@dataclass
class SpotifySearchTrack(BaseResponse):
    """A track hit from ``/search``."""

    id: str = ""
    uri: str = ""
    name: str = ""
    image_url: Optional[str] = None
    album: Optional[SpotifyEntityRef] = None
    artist: Optional[SpotifyEntityRef] = None
    spotify_url: Optional[str] = None


@dataclass
class SpotifySearchAlbum(BaseResponse):
    """An album hit from ``/search``."""

    id: str = ""
    uri: str = ""
    name: str = ""
    image_url: Optional[str] = None


@dataclass
class SpotifySearchArtist(BaseResponse):
    """An artist hit from ``/search``."""

    id: str = ""
    uri: str = ""
    name: str = ""
    image_url: Optional[str] = None


@dataclass
class SpotifySearchPlaylist(BaseResponse):
    """A playlist hit from ``/search``."""

    id: str = ""
    uri: str = ""
    name: str = ""
    image_url: Optional[str] = None


@dataclass
class SpotifySearchShow(BaseResponse):
    """A show hit from ``/search``."""

    id: str = ""
    uri: str = ""
    name: str = ""
    image_url: Optional[str] = None
    spotify_url: Optional[str] = None


@dataclass
class SpotifySearchEpisode(BaseResponse):
    """An episode hit from ``/search``."""

    id: str = ""
    uri: str = ""
    name: str = ""
    image_url: Optional[str] = None
    description: Optional[str] = None
    show: Optional[SpotifyEntityRef] = None
    spotify_url: Optional[str] = None


@dataclass
class SpotifySearchResults(BaseResponse):
    """Per-type result buckets from ``/search``."""

    tracks: List[SpotifySearchTrack] = field(default_factory=list)
    albums: List[SpotifySearchAlbum] = field(default_factory=list)
    artists: List[SpotifySearchArtist] = field(default_factory=list)
    playlists: List[SpotifySearchPlaylist] = field(default_factory=list)
    shows: List[SpotifySearchShow] = field(default_factory=list)
    episodes: List[SpotifySearchEpisode] = field(default_factory=list)
    total: int = 0


@dataclass
class SpotifySearchResponse(BaseResponse):
    """Response from ``/search``."""

    query: str = ""
    data: SpotifySearchResults = field(default_factory=SpotifySearchResults)


@dataclass
class SpotifyBatchDownloadResult(BaseResponse):
    """Summary of a ``download_playlist`` run."""

    total_requested: int = 0
    downloaded: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    failed: List[Tuple[str, str]] = field(default_factory=list)  # (track_id, error)

    @property
    def success_count(self) -> int:
        return len(self.downloaded)

    @property
    def skipped_count(self) -> int:
        return len(self.skipped)

    @property
    def failed_count(self) -> int:
        return len(self.failed)


# ==================== API Client ====================


class SpotifyStreamAPI(BaseRapidAPI):
    """
    Async client for the Spotify Stream API on RapidAPI.

    API Host: ``spotify-stream-api.p.rapidapi.com``

    Supports catalog search, track/album/artist/playlist/show/episode
    metadata, artist top tracks and releases, track recommendations, and
    direct audio downloads from time-limited stream URLs.

    Track details include ``stream_url`` (primary format) and ``streams``
    (one URL per audio format). Stream URLs need no RapidAPI headers and
    expire after about one hour.

    IDs may be passed as raw Spotify IDs, ``spotify:track:...`` URIs, or
    ``open.spotify.com`` URLs.

    Example:
        async with SpotifyStreamAPI(api_key="your_key") as api:
            found = await api.search("never gonna give you up", type="track")
            hit = found.data.tracks[0]

            track = await api.get_track(hit.id)
            print(track.name, track.artist_names, track.duration_string)

            await track.download("rick.ogg", format="OGG_VORBIS_320")
    """

    BASE_URL = "https://spotify-stream-api.p.rapidapi.com"
    DEFAULT_HOST = "spotify-stream-api.p.rapidapi.com"

    @staticmethod
    def _extract_id(value: str, kind: str) -> str:
        """Extract a Spotify ID from a raw ID, URI, or open.spotify.com URL."""
        if not value or not str(value).strip():
            raise InvalidInputError(f"{kind} ID cannot be empty.")

        val = str(value).strip()
        match = _SPOTIFY_ID_PATTERN.search(val)
        if match:
            found_kind = match.group("kind_uri") or match.group("kind_url")
            if found_kind != kind:
                raise InvalidInputError(
                    f"Expected a {kind} ID or URL, got a {found_kind}: {value!r}"
                )
            return match.group("id")

        if "://" in val or val.startswith("spotify:") or "/" in val:
            raise InvalidInputError(f"Could not parse a Spotify {kind} ID from: {value!r}")
        return val

    @staticmethod
    def _validate_page(limit: int, offset: int) -> Dict[str, int]:
        return {"limit": max(1, min(50, int(limit))), "offset": max(0, int(offset))}

    # ---------- parsers ----------

    @staticmethod
    def _parse_images(items: Any) -> List[SpotifyImage]:
        if not isinstance(items, list):
            return []
        return [
            SpotifyImage(url=str(i.get("url") or ""), width=i.get("width"), height=i.get("height"))
            for i in items
            if isinstance(i, dict)
        ]

    @staticmethod
    def _parse_artists(items: Any) -> List[SpotifyArtist]:
        if not isinstance(items, list):
            return []
        return [
            SpotifyArtist(
                id=str(a.get("id") or ""),
                type=a.get("type") or "",
                uri=a.get("uri") or "",
                spotify_url=a.get("spotify_url") or "",
                name=a.get("name") or "",
            )
            for a in items
            if isinstance(a, dict)
        ]

    @staticmethod
    def _parse_ref(data: Any) -> Optional[SpotifyEntityRef]:
        if not isinstance(data, dict):
            return None
        return SpotifyEntityRef(
            id=data.get("id"),
            type=data.get("type"),
            uri=data.get("uri"),
            spotify_url=data.get("spotify_url"),
            name=data.get("name"),
        )

    @classmethod
    def _parse_album(cls, data: Dict[str, Any]) -> SpotifyAlbum:
        copyrights = data.get("copyrights") or []
        return SpotifyAlbum(
            id=str(data.get("id") or ""),
            type=data.get("type") or "",
            uri=data.get("uri") or "",
            spotify_url=data.get("spotify_url") or "",
            name=data.get("name") or "",
            album_type=data.get("album_type"),
            release_date=data.get("release_date"),
            artists=cls._parse_artists(data.get("artists")),
            images=cls._parse_images(data.get("images")),
            available=data.get("available"),
            popularity=data.get("popularity"),
            label=data.get("label"),
            total_tracks=data.get("total_tracks"),
            copyrights=[
                SpotifyCopyright(type=c.get("type"), text=c.get("text"))
                for c in copyrights
                if isinstance(c, dict)
            ],
        )

    @classmethod
    def _parse_track(cls, data: Dict[str, Any], api: Optional["SpotifyStreamAPI"] = None) -> SpotifyTrack:
        album = data.get("album")
        streams = data.get("streams") or []
        return SpotifyTrack(
            id=str(data.get("id") or ""),
            type=data.get("type") or "",
            uri=data.get("uri") or "",
            spotify_url=data.get("spotify_url") or "",
            name=data.get("name") or "",
            popularity=data.get("popularity"),
            artists=cls._parse_artists(data.get("artists")),
            album=cls._parse_album(album) if isinstance(album, dict) else None,
            images=cls._parse_images(data.get("images")),
            duration_ms=data.get("duration_ms"),
            track_number=data.get("track_number"),
            disc_number=data.get("disc_number"),
            explicit=bool(data.get("explicit")),
            has_lyrics=data.get("has_lyrics"),
            external_ids=data.get("external_ids") or {},
            available=data.get("available"),
            added_at=data.get("added_at"),
            stream_url=data.get("stream_url"),
            streams=[
                SpotifyTrackStream(
                    format=s.get("format") or "",
                    quality=str(s.get("quality") or ""),
                    url=s.get("url") or "",
                )
                for s in streams
                if isinstance(s, dict)
            ],
            raw=data,
            _api=api,
        )

    @classmethod
    def _parse_playlist(cls, data: Dict[str, Any]) -> SpotifyPlaylist:
        owner = data.get("owner") or {}
        return SpotifyPlaylist(
            id=str(data.get("id") or ""),
            type=data.get("type") or "",
            uri=data.get("uri") or "",
            spotify_url=data.get("spotify_url") or "",
            name=data.get("name") or "",
            description=data.get("description"),
            images=cls._parse_images(data.get("images")),
            owner_id=owner.get("id") if isinstance(owner, dict) else None,
            total_tracks=data.get("total_tracks"),
            collaborative=bool(data.get("collaborative")),
        )

    @classmethod
    def _parse_show(cls, data: Dict[str, Any]) -> SpotifyShow:
        return SpotifyShow(
            id=str(data.get("id") or ""),
            type=data.get("type") or "",
            uri=data.get("uri") or "",
            spotify_url=data.get("spotify_url") or "",
            name=data.get("name") or "",
            description=data.get("description"),
            publisher=data.get("publisher"),
            language=data.get("language"),
            explicit=bool(data.get("explicit")),
            images=cls._parse_images(data.get("images")),
        )

    @classmethod
    def _parse_episode(cls, data: Dict[str, Any], api: Optional["SpotifyStreamAPI"] = None) -> SpotifyEpisode:
        show = data.get("show")
        return SpotifyEpisode(
            id=str(data.get("id") or ""),
            type=data.get("type") or "",
            uri=data.get("uri") or "",
            spotify_url=data.get("spotify_url") or "",
            name=data.get("name") or "",
            description=data.get("description"),
            duration_ms=data.get("duration_ms"),
            publish_date=data.get("publish_date"),
            language=data.get("language"),
            explicit=bool(data.get("explicit")),
            images=cls._parse_images(data.get("images")),
            show=cls._parse_show(show) if isinstance(show, dict) else None,
            added_at=data.get("added_at"),
            external_url=data.get("external_url"),
            available=data.get("available"),
            stream_url=data.get("stream_url"),
            raw=data,
            _api=api,
        )

    @staticmethod
    def _page_fields(data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "total": int(data.get("total") or 0),
            "offset": int(data.get("offset") or 0),
            "limit": int(data.get("limit") or 0),
            "next_offset": data.get("next_offset"),
        }

    # ---------- endpoints ----------

    @with_retry(max_attempts=3, delay=1.0)
    async def search(
        self,
        query: str,
        limit: int = 10,
        type: Optional[Union[str, List[str]]] = None,
    ) -> SpotifySearchResponse:
        """
        Search the Spotify catalog.

        Args:
            query: Search text.
            limit: Maximum results per type (1-50, default: 10).
            type: Result types to include, as a comma-separated string or
                list (e.g. ``"track,album"`` or ``["track", "album"]``).
                Defaults to the server default (all types).

        Returns:
            SpotifySearchResponse with per-type buckets in ``data``.

        Raises:
            InvalidInputError: If the query is empty.
            AuthenticationError: If the RapidAPI key is rejected.
            ClientError: On 4xx responses.
            RequestError: On network or server failures.
        """
        q = (query or "").strip()
        if not q:
            raise InvalidInputError("Search query cannot be empty.")

        params: Dict[str, Any] = {"q": q, "limit": max(1, min(50, int(limit)))}
        if type is not None:
            params["type"] = ",".join(type) if isinstance(type, (list, tuple)) else str(type)

        data = await self._make_request("GET", "/search", params=params)
        if not isinstance(data, dict) or not isinstance(data.get("data"), dict):
            raise SpotifyError("Unexpected response shape from /search", endpoint="/search")

        results = data["data"]

        def items(key: str) -> List[Dict[str, Any]]:
            value = results.get(key)
            return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []

        parsed = SpotifySearchResults(
            tracks=[
                SpotifySearchTrack(
                    id=str(t.get("id") or ""),
                    uri=t.get("uri") or "",
                    name=t.get("name") or "",
                    image_url=t.get("image_url"),
                    album=self._parse_ref(t.get("album")),
                    artist=self._parse_ref(t.get("artist")),
                    spotify_url=t.get("spotify_url"),
                )
                for t in items("tracks")
            ],
            albums=[
                SpotifySearchAlbum(
                    id=str(a.get("id") or ""), uri=a.get("uri") or "",
                    name=a.get("name") or "", image_url=a.get("image_url"),
                )
                for a in items("albums")
            ],
            artists=[
                SpotifySearchArtist(
                    id=str(a.get("id") or ""), uri=a.get("uri") or "",
                    name=a.get("name") or "", image_url=a.get("image_url"),
                )
                for a in items("artists")
            ],
            playlists=[
                SpotifySearchPlaylist(
                    id=str(p.get("id") or ""), uri=p.get("uri") or "",
                    name=p.get("name") or "", image_url=p.get("image_url"),
                )
                for p in items("playlists")
            ],
            shows=[
                SpotifySearchShow(
                    id=str(s.get("id") or ""), uri=s.get("uri") or "",
                    name=s.get("name") or "", image_url=s.get("image_url"),
                    spotify_url=s.get("spotify_url"),
                )
                for s in items("shows")
            ],
            episodes=[
                SpotifySearchEpisode(
                    id=str(e.get("id") or ""), uri=e.get("uri") or "",
                    name=e.get("name") or "", image_url=e.get("image_url"),
                    description=e.get("description"),
                    show=self._parse_ref(e.get("show")),
                    spotify_url=e.get("spotify_url"),
                )
                for e in items("episodes")
            ],
            total=int(results.get("total") or 0),
        )
        return SpotifySearchResponse(query=data.get("query") or q, data=parsed)

    @with_retry(max_attempts=3, delay=1.0)
    async def get_track(self, track_id_or_url: str) -> SpotifyTrack:
        """
        Fetch full track details, including direct stream URLs.

        Args:
            track_id_or_url: Spotify track ID, ``spotify:track:...`` URI,
                or ``open.spotify.com/track/...`` URL.

        Returns:
            SpotifyTrack with ``stream_url`` and per-format ``streams``.
        """
        track_id = self._extract_id(track_id_or_url, "track")
        data = await self._make_request("GET", f"/track/{track_id}")
        if not isinstance(data, dict):
            raise SpotifyError("Unexpected response shape from /track", endpoint="/track")
        return self._parse_track(data, api=self)

    @with_retry(max_attempts=3, delay=1.0)
    async def get_album(self, album_id_or_url: str) -> SpotifyAlbum:
        """Fetch full album details (label, copyrights, popularity)."""
        album_id = self._extract_id(album_id_or_url, "album")
        data = await self._make_request("GET", f"/album/{album_id}")
        if not isinstance(data, dict):
            raise SpotifyError("Unexpected response shape from /album", endpoint="/album")
        return self._parse_album(data)

    @with_retry(max_attempts=3, delay=1.0)
    async def get_album_tracks(
        self, album_id_or_url: str, limit: int = 20, offset: int = 0
    ) -> SpotifyTrackPage:
        """Fetch a page of an album's tracks."""
        album_id = self._extract_id(album_id_or_url, "album")
        params = self._validate_page(limit, offset)
        data = await self._make_request("GET", f"/album/{album_id}/tracks", params=params)
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise SpotifyError("Unexpected response shape from /album/tracks", endpoint="/album/tracks")
        return SpotifyTrackPage(
            items=[self._parse_track(t, api=self) for t in data["items"] if isinstance(t, dict)],
            **self._page_fields(data),
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def get_artist(self, artist_id_or_url: str) -> SpotifyArtistDetail:
        """Fetch full artist details (genres, popularity, biography)."""
        artist_id = self._extract_id(artist_id_or_url, "artist")
        data = await self._make_request("GET", f"/artist/{artist_id}")
        if not isinstance(data, dict):
            raise SpotifyError("Unexpected response shape from /artist", endpoint="/artist")
        return SpotifyArtistDetail(
            id=str(data.get("id") or ""),
            type=data.get("type") or "",
            uri=data.get("uri") or "",
            spotify_url=data.get("spotify_url") or "",
            name=data.get("name") or "",
            popularity=data.get("popularity"),
            genres=data.get("genres") or [],
            images=self._parse_images(data.get("images")),
            biography=data.get("biography") or [],
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def get_artist_albums(
        self,
        artist_id_or_url: str,
        include_groups: str = "album,single",
        limit: int = 20,
        offset: int = 0,
    ) -> SpotifyAlbumPage:
        """
        Fetch a page of an artist's releases.

        Args:
            artist_id_or_url: Spotify artist ID, URI, or URL.
            include_groups: Comma-separated release groups to include
                (``album``, ``single``, ``compilation``, ``appears_on``).
            limit: Page size (1-50, default: 20).
            offset: Number of releases to skip.
        """
        artist_id = self._extract_id(artist_id_or_url, "artist")
        params = self._validate_page(limit, offset)
        params["include_groups"] = include_groups
        data = await self._make_request("GET", f"/artist/{artist_id}/albums", params=params)
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise SpotifyError("Unexpected response shape from /artist/albums", endpoint="/artist/albums")
        return SpotifyAlbumPage(
            items=[self._parse_album(a) for a in data["items"] if isinstance(a, dict)],
            **self._page_fields(data),
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def get_artist_top_tracks(self, artist_id_or_url: str) -> SpotifyTopTracks:
        """Fetch an artist's most popular tracks."""
        artist_id = self._extract_id(artist_id_or_url, "artist")
        data = await self._make_request("GET", f"/artist/{artist_id}/top-tracks")
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise SpotifyError("Unexpected response shape from /artist/top-tracks", endpoint="/artist/top-tracks")
        return SpotifyTopTracks(
            items=[self._parse_track(t, api=self) for t in data["items"] if isinstance(t, dict)],
            total=int(data.get("total") or 0),
            countries=data.get("countries") or [],
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def get_playlist(self, playlist_id_or_url: str) -> SpotifyPlaylist:
        """Fetch playlist details."""
        playlist_id = self._extract_id(playlist_id_or_url, "playlist")
        data = await self._make_request("GET", f"/playlist/{playlist_id}")
        if not isinstance(data, dict):
            raise SpotifyError("Unexpected response shape from /playlist", endpoint="/playlist")
        return self._parse_playlist(data)

    @with_retry(max_attempts=3, delay=1.0)
    async def get_playlist_tracks(
        self, playlist_id_or_url: str, limit: int = 20, offset: int = 0
    ) -> SpotifyTrackPage:
        """Fetch a page of a playlist's tracks (with ``added_at``)."""
        playlist_id = self._extract_id(playlist_id_or_url, "playlist")
        params = self._validate_page(limit, offset)
        data = await self._make_request("GET", f"/playlist/{playlist_id}/tracks", params=params)
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise SpotifyError("Unexpected response shape from /playlist/tracks", endpoint="/playlist/tracks")
        return SpotifyTrackPage(
            items=[self._parse_track(t, api=self) for t in data["items"] if isinstance(t, dict)],
            **self._page_fields(data),
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def get_show(self, show_id_or_url: str) -> SpotifyShow:
        """Fetch podcast show details."""
        show_id = self._extract_id(show_id_or_url, "show")
        data = await self._make_request("GET", f"/show/{show_id}")
        if not isinstance(data, dict):
            raise SpotifyError("Unexpected response shape from /show", endpoint="/show")
        return self._parse_show(data)

    @with_retry(max_attempts=3, delay=1.0)
    async def get_show_episodes(
        self, show_id_or_url: str, limit: int = 20, offset: int = 0
    ) -> SpotifyEpisodePage:
        """Fetch a page of a podcast show's episodes."""
        show_id = self._extract_id(show_id_or_url, "show")
        params = self._validate_page(limit, offset)
        data = await self._make_request("GET", f"/show/{show_id}/episodes", params=params)
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise SpotifyError("Unexpected response shape from /show/episodes", endpoint="/show/episodes")
        return SpotifyEpisodePage(
            items=[self._parse_episode(e, api=self) for e in data["items"] if isinstance(e, dict)],
            **self._page_fields(data),
        )

    @with_retry(max_attempts=3, delay=1.0)
    async def get_episode(self, episode_id_or_url: str) -> SpotifyEpisode:
        """Fetch podcast episode details, including its direct stream URL."""
        episode_id = self._extract_id(episode_id_or_url, "episode")
        data = await self._make_request("GET", f"/episode/{episode_id}")
        if not isinstance(data, dict):
            raise SpotifyError("Unexpected response shape from /episode", endpoint="/episode")
        return self._parse_episode(data, api=self)

    @with_retry(max_attempts=3, delay=1.0)
    async def get_recommendations(self, track_id_or_url: str) -> SpotifyRecommendations:
        """Fetch playlist recommendations seeded from a track."""
        track_id = self._extract_id(track_id_or_url, "track")
        data = await self._make_request("GET", f"/recommendations/{track_id}")
        if not isinstance(data, dict):
            raise SpotifyError("Unexpected response shape from /recommendations", endpoint="/recommendations")
        playlists = data.get("playlists") or []
        return SpotifyRecommendations(
            seed=str(data.get("seed") or track_id),
            playlists=[self._parse_playlist(p) for p in playlists if isinstance(p, dict)],
            total=int(data.get("total") or 0),
        )

    async def download_track(
        self,
        track_id_or_url: str,
        file_path: Optional[Union[str, Path]] = None,
        format: Optional[str] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> str:
        """
        Fetch a track and download its audio in one call.

        Args:
            track_id_or_url: Spotify track ID, URI, or URL.
            file_path: Destination path. If None, defaults to
                ``spotify_<track_id>.<ext>``.
            format: Optional stream format (e.g. ``OGG_VORBIS_320``).
                Defaults to the primary stream.
            show_progress: Whether to log download progress.
            progress_callback: Optional callback (bytes_downloaded, total_bytes).
            session: Optional aiohttp ClientSession.

        Returns:
            Path string to the saved file.
        """
        track = await self.get_track(track_id_or_url)
        return await track.download(
            file_path=file_path,
            format=format,
            show_progress=show_progress,
            progress_callback=progress_callback,
            session=session,
        )

    # -------------------- Convenience helpers --------------------

    async def search_tracks(self, query: str, limit: int = 10) -> List[SpotifySearchTrack]:
        """Search tracks only. Shorthand for ``search(query, type="track").data.tracks``."""
        return (await self.search(query, limit=limit, type="track")).data.tracks

    async def search_albums(self, query: str, limit: int = 10) -> List[SpotifySearchAlbum]:
        """Search albums only."""
        return (await self.search(query, limit=limit, type="album")).data.albums

    async def search_artists(self, query: str, limit: int = 10) -> List[SpotifySearchArtist]:
        """Search artists only."""
        return (await self.search(query, limit=limit, type="artist")).data.artists

    async def search_playlists(self, query: str, limit: int = 10) -> List[SpotifySearchPlaylist]:
        """Search playlists only."""
        return (await self.search(query, limit=limit, type="playlist")).data.playlists

    async def search_shows(self, query: str, limit: int = 10) -> List[SpotifySearchShow]:
        """Search podcast shows only."""
        return (await self.search(query, limit=limit, type="show")).data.shows

    async def search_episodes(self, query: str, limit: int = 10) -> List[SpotifySearchEpisode]:
        """Search podcast episodes only."""
        return (await self.search(query, limit=limit, type="audio_episode")).data.episodes

    async def quick_download(
        self,
        query_or_id: str,
        output_path: Optional[Union[str, Path]] = None,
        format: Optional[str] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """
        One-liner search and download helper.

        If a track ID, URI, or URL is provided, downloads it directly. If a
        text query is provided, searches Spotify and downloads the top track.

        Args:
            query_or_id: Track ID, URI, URL, or search query text.
            output_path: Optional destination file path.
            format: Optional stream format (e.g. ``OGG_VORBIS_160``).
            show_progress: Whether to log download progress.
            progress_callback: Optional progress callback.

        Returns:
            Path string to the saved file.
        """
        target = (query_or_id or "").strip()
        if not target:
            raise InvalidInputError("query_or_id cannot be empty.")

        track_id: Optional[str] = None
        match = _SPOTIFY_ID_PATTERN.search(target)
        if match and (match.group("kind_uri") or match.group("kind_url")) == "track":
            track_id = match.group("id")
        elif len(target) == 22 and target.isalnum() and " " not in target:
            track_id = target

        if track_id is None:
            tracks = await self.search_tracks(target, limit=1)
            if not tracks:
                raise InvalidInputError(f"No Spotify tracks found matching: {target!r}")
            track_id = tracks[0].id

        return await self.download_track(
            track_id,
            file_path=output_path,
            format=format,
            show_progress=show_progress,
            progress_callback=progress_callback,
        )

    async def download_playlist(
        self,
        playlist_id_or_url: str,
        output_dir: Union[str, Path] = "spotify_downloads",
        max_tracks: Optional[int] = None,
        format: Optional[str] = None,
        skip_existing: bool = True,
        concurrency: int = 3,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> SpotifyBatchDownloadResult:
        """
        Download every playable track of a playlist concurrently.

        Args:
            playlist_id_or_url: Playlist ID, URI, or URL.
            output_dir: Local destination directory.
            max_tracks: Stop after this many tracks (default: whole playlist).
            format: Optional stream format (e.g. ``OGG_VORBIS_320``).
                Defaults to each track's primary stream.
            skip_existing: Skip tracks whose file already exists.
            concurrency: Maximum concurrent downloads.
            progress_callback: Optional callback (filename, current_index, total).

        Returns:
            SpotifyBatchDownloadResult with downloaded paths, skipped and
            failed track ids.
        """
        dest_dir = Path(output_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        items: List[SpotifyTrack] = []
        offset = 0
        while True:
            page = await self.get_playlist_tracks(playlist_id_or_url, limit=50, offset=offset)
            items.extend(page.items)
            if max_tracks is not None and len(items) >= max_tracks:
                items = items[:max_tracks]
                break
            if not page.has_more or not page.items:
                break
            offset = page.next_offset

        result = SpotifyBatchDownloadResult(total_requested=len(items))
        sem = asyncio.Semaphore(max(1, concurrency))
        lock = asyncio.Lock()
        completed = 0
        total = len(items)

        async def _worker(index: int, item: SpotifyTrack) -> None:
            nonlocal completed
            async with sem:
                name = f"{index:02d}_{item.id}"
                try:
                    async with lock:
                        completed += 1
                        if progress_callback:
                            progress_callback(name, completed, total)

                    if item.available is False:
                        async with lock:
                            result.skipped.append(item.id)
                        return

                    track = await self.get_track(item.id)
                    if track.available is False:
                        async with lock:
                            result.skipped.append(item.id)
                        return

                    if format is not None:
                        ext = _stream_extension(track.stream_for(format).format)
                    else:
                        ext = _stream_extension(track.streams[0].format) if track.streams else ".ogg"
                    file_path = dest_dir / f"{name}{ext}"

                    if skip_existing and file_path.exists() and file_path.stat().st_size > 0:
                        async with lock:
                            result.skipped.append(item.id)
                        return

                    saved = await track.download(
                        file_path=file_path,
                        format=format,
                        session=self._session,
                    )
                    async with lock:
                        if saved:
                            result.downloaded.append(saved)
                        else:
                            result.failed.append((item.id, "download returned no file"))
                except Exception as e:
                    async with lock:
                        result.failed.append((item.id, str(e)))

        await asyncio.gather(*(_worker(i + 1, t) for i, t in enumerate(items)))
        return result
