import pytest
from unittest.mock import AsyncMock, patch

from ayyad_apis.ytds import (
    YTDSAPI,
    YTDSError,
    YTDSSearchResponse,
    YTDSSearchResult,
    YTDSStreamUrl,
    YTDSVideoInfo,
)
from ayyad_apis.utils import InvalidInputError


@pytest.fixture
def api_key():
    return "test_rapidapi_key"


def test_api_constants(api_key):
    client = YTDSAPI(api_key=api_key)
    assert client.BASE_URL == "https://youtube-video-downloader-and-stream-api.p.rapidapi.com"
    assert client.DEFAULT_HOST == "youtube-video-downloader-and-stream-api.p.rapidapi.com"
    assert client.rapidapi_host == "youtube-video-downloader-and-stream-api.p.rapidapi.com"


def test_extract_video_id():
    extract = YTDSAPI._extract_video_id
    assert extract("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    with pytest.raises(InvalidInputError):
        extract("")


@pytest.mark.asyncio
async def test_get_info(api_key):
    async with YTDSAPI(api_key=api_key) as client:
        mock_response = {
            "videoDetails": {
                "videoId": "dQw4w9WgXcQ",
                "title": "Rick Astley - Never Gonna Give You Up",
                "lengthSeconds": "213",
                "channelId": "UCuAXFkgsw1L7xaCfnd5JJOw",
                "author": "Rick Astley",
                "shortDescription": "Official video",
                "viewCount": "1580000000",
                "keywords": ["rick", "astley"],
                "isLiveContent": False,
                "thumbnail": {"thumbnails": [{"url": "https://i.ytimg.com/hq.jpg", "width": 480, "height": 360}]},
            },
            "streamingData": {
                "expiresInSeconds": "21540",
                "formats": [{"itag": 18, "url": "https://u"}],
                "adaptiveFormats": [{"itag": 137, "url": "https://u2"}],
            },
            "playabilityStatus": {"status": "OK"},
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=mock_response)) as mock_req:
            info = await client.get_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
            mock_req.assert_called_once_with("GET", "/info", params={"video_id": "dQw4w9WgXcQ"})
            assert isinstance(info, YTDSVideoInfo)
            assert info.id == "dQw4w9WgXcQ"
            assert info.title == "Rick Astley - Never Gonna Give You Up"
            assert info.duration == 213
            assert info.duration_string == "3:33"
            assert info.channel == "Rick Astley"
            assert info.view_count == 1580000000
            assert info.playability_status == "OK"
            assert info.thumbnail == "https://i.ytimg.com/hq.jpg"
            assert len(info.formats) == 1 and len(info.adaptive_formats) == 1
            assert info.raw is mock_response


@pytest.mark.asyncio
async def test_search(api_key):
    async with YTDSAPI(api_key=api_key) as client:
        mock_response = {
            "query": "never gonna give you up",
            "count": 1,
            "results": [
                {
                    "video_id": "dQw4w9WgXcQ",
                    "title": "Rick Astley - Never Gonna Give You Up",
                    "channel": "Rick Astley",
                    "channel_id": "UCuAXFkgsw1L7xaCfnd5JJOw",
                    "duration": "3:34",
                    "duration_seconds": 214,
                    "views": "1,841,161,093 views",
                    "short_views": "1.8B views",
                    "published_time": "17 years ago",
                    "is_live": False,
                    "badges": ["CC"],
                    "thumbnail": "https://i.ytimg.com/sd.jpg",
                    "thumbnails": [{"url": "https://i.ytimg.com/d.jpg", "width": 120, "height": 90}],
                }
            ],
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=mock_response)) as mock_req:
            res = await client.search("never gonna give you up")
            mock_req.assert_called_once_with("GET", "/search", params={"q": "never gonna give you up"})
            assert isinstance(res, YTDSSearchResponse)
            assert res.count == 1
            assert len(res) == 1
            r0 = res[0]
            assert isinstance(r0, YTDSSearchResult)
            assert r0.video_id == "dQw4w9WgXcQ"
            assert r0.duration_seconds == 214
            assert r0.badges == ["CC"]
            assert r0.thumbnails[0].url == "https://i.ytimg.com/d.jpg"
            assert list(res)[0] is r0

    with pytest.raises(InvalidInputError):
        async with YTDSAPI(api_key=api_key) as client:
            await client.search("   ")


@pytest.mark.asyncio
async def test_stream_url(api_key):
    async with YTDSAPI(api_key=api_key) as client:
        mock_response = {
            "status": "ok",
            "video_id": "dQw4w9WgXcQ",
            "quality": "720p+256k",
            "file_format": "mp4",
            "stream_url": "https://ytds.example/stream/playback?sig=abc",
            "expires_at": 1795328640,
            "expires_in_seconds": 21600,
            "start_time": None,
            "duration": None,
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=mock_response)) as mock_req:
            s = await client.stream_url("dQw4w9WgXcQ", quality="720p+256k", audio_quality="256k")
            assert mock_req.call_args.args == ("GET", "/stream")
            assert mock_req.call_args.kwargs["params"] == {
                "video_id": "dQw4w9WgXcQ", "quality": "720p+256k",
                "file_format": "mp4", "audio_quality": "256k",
            }
            assert isinstance(s, YTDSStreamUrl)
            assert s.url == s.stream_url == mock_response["stream_url"]
            assert s.expires_in_seconds == 21600

    with pytest.raises(InvalidInputError):
        async with YTDSAPI(api_key=api_key) as client:
            await client.stream_url("dQw4w9WgXcQ", file_format="avi")


@pytest.mark.asyncio
async def test_stream_url_clip_params(api_key):
    async with YTDSAPI(api_key=api_key) as client:
        mock_response = {
            "status": "ok", "video_id": "dQw4w9WgXcQ", "quality": "360p", "file_format": "mp4",
            "stream_url": "https://x", "expires_at": 1, "expires_in_seconds": 10,
            "start_time": 30.0, "duration": 20.0,
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=mock_response)) as mock_req:
            s = await client.stream_url("dQw4w9WgXcQ", start_time="01:30", duration=20)
            params = mock_req.call_args.kwargs["params"]
            assert params["start_time"] == "01:30"
            assert params["duration"] == "20"
            assert s.start_time == 30.0 and s.duration == 20.0


@pytest.mark.asyncio
async def test_download(api_key):
    async with YTDSAPI(api_key=api_key) as client:
        stream = YTDSStreamUrl(video_id="dQw4w9WgXcQ", stream_url="https://cdn/x.mp4", file_format="mp4")
        with patch.object(client, "stream_url", new=AsyncMock(return_value=stream)), \
             patch("ayyad_apis.ytds.core._download_file", new=AsyncMock(return_value="/tmp/yt.mp4")) as dl:
            path = await client.download("dQw4w9WgXcQ", "/tmp/yt.mp4", quality="360p")
            assert path == "/tmp/yt.mp4"
            assert dl.call_args.args[0] == "https://cdn/x.mp4"
            assert dl.call_args.kwargs["default_ext"] == ".mp4"


@pytest.mark.asyncio
async def test_quick_download_via_search(api_key):
    async with YTDSAPI(api_key=api_key) as client:
        result = YTDSSearchResult(video_id="abc123", title="t", _api=client)
        search_res = YTDSSearchResponse(query="q", count=1, results=[result])
        stream = YTDSStreamUrl(video_id="abc123", stream_url="https://cdn/x.mp4")
        with patch.object(client, "search", new=AsyncMock(return_value=search_res)), \
             patch.object(client, "stream_url", new=AsyncMock(return_value=stream)), \
             patch("ayyad_apis.ytds.core._download_file", new=AsyncMock(return_value="/tmp/q.mp4")):
            path = await client.quick_download("some song", "/tmp/q.mp4")
            assert path == "/tmp/q.mp4"

    with pytest.raises(InvalidInputError):
        async with YTDSAPI(api_key=api_key) as client:
            with patch.object(client, "search", new=AsyncMock(return_value=YTDSSearchResponse())):
                await client.quick_download("no results here")
