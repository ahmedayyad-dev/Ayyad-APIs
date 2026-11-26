import pytest
from unittest.mock import AsyncMock, patch

from ayyad_apis.spotify import (
    SpotifyStreamAPI,
    SpotifyAPI,
    SpotifyArtist,
    SpotifyAlbumPage,
    SpotifySearchResponse,
    SpotifyShow,
    SpotifyEpisode,
    SpotifyRecommendations,
    SpotifyTopTracks,
    SpotifyTrack,
    SpotifyError,
)
from ayyad_apis.ytds import YTDSAPI
from ayyad_apis.utils import InvalidInputError

TRACK_ID = "4PTG3Z6ehGkBFwjybzWkR8"


@pytest.fixture
def api_key():
    return "test_rapidapi_key"


def test_api_alias_and_constants(api_key):
    assert SpotifyAPI is SpotifyStreamAPI
    client = SpotifyStreamAPI(api_key=api_key)
    assert client.BASE_URL == "https://spotify-stream-api.p.rapidapi.com"
    assert client.DEFAULT_HOST == "spotify-stream-api.p.rapidapi.com"


def test_extract_id():
    extract = SpotifyStreamAPI._extract_id
    assert extract(TRACK_ID, "track") == TRACK_ID
    assert extract(f"spotify:track:{TRACK_ID}", "track") == TRACK_ID
    assert extract(f"https://open.spotify.com/track/{TRACK_ID}?si=xyz", "track") == TRACK_ID
    assert extract(f"https://open.spotify.com/intl-de/track/{TRACK_ID}", "track") == TRACK_ID

    with pytest.raises(InvalidInputError):
        extract(f"spotify:album:{TRACK_ID}", "track")
    with pytest.raises(InvalidInputError):
        extract("https://example.com/other", "track")
    with pytest.raises(InvalidInputError):
        extract("", "track")


@pytest.mark.asyncio
async def test_search(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        mock_response = {
            "query": "never gonna give you up",
            "data": {
                "tracks": [
                    {
                        "id": TRACK_ID,
                        "uri": f"spotify:track:{TRACK_ID}",
                        "name": "Never Gonna Give You Up",
                        "image_url": "https://img",
                        "album": {"id": "6eUW0wxWtzkFdaEFsTJto6", "name": "Whenever You Need Somebody"},
                        "artist": {"id": "0gxyHStUsqpMadRV0Di1Qt", "name": "Rick Astley"},
                        "spotify_url": "https://open.spotify.com/track/" + TRACK_ID,
                    }
                ],
                "albums": [], "artists": [], "playlists": [], "shows": [], "episodes": [],
                "total": 1,
            },
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=mock_response)) as mock_req:
            res = await client.search("never gonna give you up", type=["track"], limit=3)
            mock_req.assert_called_once_with(
                "GET", "/search", params={"q": "never gonna give you up", "limit": 3, "type": "track"}
            )
            assert isinstance(res, SpotifySearchResponse)
            hit = res.data.tracks[0]
            assert hit.id == TRACK_ID
            assert hit.artist.name == "Rick Astley"
            assert res.data.total == 1

    with pytest.raises(InvalidInputError):
        async with SpotifyStreamAPI(api_key=api_key) as client:
            await client.search("")


@pytest.mark.asyncio
async def test_get_track(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        mock_response = {
            "id": TRACK_ID, "type": "track", "uri": f"spotify:track:{TRACK_ID}",
            "spotify_url": "https://open.spotify.com/track/" + TRACK_ID,
            "name": "Never Gonna Give You Up",
            "popularity": 74,
            "artists": [{"id": "0gxyHStUsqpMadRV0Di1Qt", "type": "artist", "uri": "", "spotify_url": "", "name": "Rick Astley"}],
            "album": {"id": "6eUW0wxWtzkFdaEFsTJto6", "type": "album", "uri": "", "spotify_url": "", "name": "Whenever You Need Somebody", "album_type": "single"},
            "images": [{"url": "https://img640", "width": 640, "height": 640}, {"url": "https://img64", "width": 64, "height": 64}],
            "duration_ms": 213573,
            "track_number": 1, "disc_number": 1, "explicit": False, "has_lyrics": True,
            "external_ids": {"isrc": "GBARL9300135"},
            "stream_url": "https://sp.example/stream/abc",
            "streams": [
                {"format": "OGG_VORBIS_160", "quality": "160", "url": "https://sp.example/stream/abc"},
                {"format": "OGG_VORBIS_320", "quality": "320", "url": "https://sp.example/stream/def"},
                {"format": "AAC_24", "quality": "24", "url": "https://sp.example/stream/ghi"},
            ],
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=mock_response)) as mock_req:
            track = await client.get_track(f"spotify:track:{TRACK_ID}")
            mock_req.assert_called_once_with("GET", f"/track/{TRACK_ID}")
            assert isinstance(track, SpotifyTrack)
            assert track.name == "Never Gonna Give You Up"
            assert track.artist_names == "Rick Astley"
            assert track.duration_string == "3:33"
            assert track.album.name == "Whenever You Need Somebody"
            assert track.image_url == "https://img640"
            assert len(track.streams) == 3
            assert track.stream_for("ogg_vorbis_320").url == "https://sp.example/stream/def"

        with pytest.raises(InvalidInputError):
            track.stream_for("MP3_999")

        with patch("ayyad_apis.spotify.core._download_file", new=AsyncMock(return_value="/tmp/t.ogg")) as dl:
            path = await track.download("/tmp/t.ogg", format="OGG_VORBIS_160")
            assert path == "/tmp/t.ogg"
            assert dl.call_args.args[0] == "https://sp.example/stream/abc"

        with pytest.raises(SpotifyError):
            unbound = SpotifyTrack(id="x")
            await unbound.download()


@pytest.mark.asyncio
async def test_get_album_and_tracks_page(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "id": "6eUW0wxWtzkFdaEFsTJto6", "type": "album", "uri": "", "spotify_url": "",
            "name": "Whenever You Need Somebody", "label": "BMG", "total_tracks": 10,
            "copyrights": [{"type": "C", "text": "(c) 1987"}],
        })):
            album = await client.get_album("https://open.spotify.com/intl-fr/album/6eUW0wxWtzkFdaEFsTJto6")
            assert album.label == "BMG"
            assert album.copyrights[0].text == "(c) 1987"

        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "items": [{"id": TRACK_ID, "type": "track", "name": "Never Gonna Give You Up"}],
            "total": 10, "offset": 0, "limit": 3, "next_offset": 3,
        })) as mock_req:
            page = await client.get_album_tracks("6eUW0wxWtzkFdaEFsTJto6", limit=3)
            assert isinstance(page, type(page)) and page.has_more
            assert page[0].name == "Never Gonna Give You Up"
            assert mock_req.call_args.kwargs["params"] == {"limit": 3, "offset": 0}


@pytest.mark.asyncio
async def test_artist_endpoints(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "id": "0gxyHStUsqpMadRV0Di1Qt", "type": "artist", "uri": "", "spotify_url": "",
            "name": "Rick Astley", "popularity": 80, "genres": ["pop"], "images": [], "biography": ["Bio"],
        })):
            artist = await client.get_artist("0gxyHStUsqpMadRV0Di1Qt")
            assert artist.genres == ["pop"] and artist.biography == ["Bio"]

        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "items": [{"id": "a1", "type": "album", "name": "Album"}],
            "total": 55, "offset": 0, "limit": 20, "next_offset": 20,
        })):
            releases = await client.get_artist_albums("0gxyHStUsqpMadRV0Di1Qt", include_groups="album")
            assert releases.total == 55 and releases[0].id == "a1"

        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "items": [{"id": TRACK_ID, "type": "track", "name": "NGGYU"}],
            "total": 10, "countries": ["EG", "US"],
        })) as mock_req:
            top = await client.get_artist_top_tracks("0gxyHStUsqpMadRV0Di1Qt")
            assert isinstance(top, SpotifyTopTracks)
            assert top.countries == ["EG", "US"]
            mock_req.assert_called_once_with("GET", "/artist/0gxyHStUsqpMadRV0Di1Qt/top-tracks")


@pytest.mark.asyncio
async def test_playlist_show_episode_recommendations(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "id": "19RcUUR4b9oxhcREqD8Xoq", "type": "playlist", "uri": "", "spotify_url": "",
            "name": "Greatest Hits", "owner": {"id": "owner1"}, "total_tracks": 20, "collaborative": False,
        })):
            pl = await client.get_playlist("19RcUUR4b9oxhcREqD8Xoq")
            assert pl.owner_id == "owner1" and pl.total_tracks == 20

        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "id": "s1", "type": "show", "uri": "", "spotify_url": "", "name": "Big Tech",
            "publisher": "Alex", "language": "en", "explicit": False, "images": [],
        })):
            show = await client.get_show("s1")
            assert isinstance(show, SpotifyShow) and show.publisher == "Alex"

        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "id": "e1", "type": "episode", "uri": "", "spotify_url": "", "name": "Ep one",
            "duration_ms": 60000, "explicit": False, "stream_url": "https://sp.example/stream/e1",
            "show": {"id": "s1", "type": "show", "uri": "", "spotify_url": "", "name": "Big Tech"},
        })):
            ep = await client.get_episode("e1")
            assert isinstance(ep, SpotifyEpisode) and ep.show.id == "s1"
            assert ep.duration_string == "1:00"
            with patch("ayyad_apis.spotify.core._download_file", new=AsyncMock(return_value="/tmp/e.mp3")) as dl:
                await ep.download("/tmp/e.mp3")
                assert dl.call_args.kwargs["default_ext"] == ".mp3"

        with patch.object(client, "_make_request", new=AsyncMock(return_value={
            "seed": TRACK_ID, "playlists": [{"id": "p1", "type": "playlist", "name": "Radio"}], "total": 1,
        })) as mock_req:
            rec = await client.get_recommendations(TRACK_ID)
            assert isinstance(rec, SpotifyRecommendations) and rec.seed == TRACK_ID
            mock_req.assert_called_once_with("GET", f"/recommendations/{TRACK_ID}")


@pytest.mark.asyncio
async def test_download_track_one_call(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        track_payload = {
            "id": TRACK_ID, "type": "track", "name": "NGGYU", "stream_url": "https://sp/x",
            "streams": [{"format": "OGG_VORBIS_96", "quality": "96", "url": "https://sp/y"}],
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=track_payload)), \
             patch("ayyad_apis.spotify.core._download_file", new=AsyncMock(return_value="/tmp/dl.ogg")) as dl:
            path = await client.download_track(TRACK_ID, "/tmp/dl.ogg", format="OGG_VORBIS_96")
            assert path == "/tmp/dl.ogg"
            assert dl.call_args.args[0] == "https://sp/y"
            assert dl.call_args.kwargs["default_ext"] == ".ogg"


def test_page_limit_clamping(api_key):
    validate = SpotifyStreamAPI._validate_page
    assert validate(999, -5) == {"limit": 50, "offset": 0}
    assert validate(10, 20) == {"limit": 10, "offset": 20}


@pytest.mark.asyncio
async def test_from_env(monkeypatch, api_key):
    from ayyad_apis.utils import InvalidInputError
    monkeypatch.setenv("RAPIDAPI_KEY", api_key)
    client = SpotifyStreamAPI.from_env()
    assert client.api_key == api_key

    monkeypatch.setenv("MY_KEY", api_key)
    client = YTDSAPI.from_env(env_var="MY_KEY", timeout=99)
    assert client.api_key == api_key and client.timeout.total == 99

    monkeypatch.delenv("RAPIDAPI_KEY", raising=False)
    with pytest.raises(InvalidInputError, match="not set or empty"):
        SpotifyStreamAPI.from_env()


@pytest.mark.asyncio
async def test_search_shortcuts_real(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        mock = {
            "query": "q",
            "data": {
                "tracks": [{"id": TRACK_ID, "uri": "", "name": "NGGYU"}],
                "albums": [{"id": "a1", "uri": "", "name": "A"}],
                "artists": [{"id": "r1", "uri": "", "name": "R"}],
                "playlists": [{"id": "p1", "uri": "", "name": "P"}],
                "shows": [{"id": "s1", "uri": "", "name": "S"}],
                "episodes": [{"id": "e1", "uri": "", "name": "E"}],
                "total": 6,
            },
        }
        with patch.object(client, "_make_request", new=AsyncMock(return_value=mock)) as req:
            tracks = await client.search_tracks("q")
            assert tracks[0].id == TRACK_ID
            assert req.call_args.kwargs["params"]["type"] == "track"

            await client.search_albums("q")
            assert req.call_args.kwargs["params"]["type"] == "album"

            await client.search_episodes("q")
            assert req.call_args.kwargs["params"]["type"] == "audio_episode"


@pytest.mark.asyncio
async def test_quick_download_variants(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        dl = AsyncMock(return_value="/tmp/q.ogg")
        search = AsyncMock(return_value=[type("T", (), {"id": "searchedid22charssssss"})()])
        with patch.object(client, "download_track", new=dl), \
             patch.object(client, "search_tracks", new=search):
            await client.quick_download(f"spotify:track:{TRACK_ID}", "/tmp/q.ogg")
            assert dl.call_args.args[0] == TRACK_ID

            await client.quick_download(TRACK_ID, "/tmp/q.ogg")
            assert dl.call_args.args[0] == TRACK_ID

            await client.quick_download("never gonna give you up", "/tmp/q.ogg")
            assert dl.call_args.args[0] == "searchedid22charssssss"

        with pytest.raises(InvalidInputError):
            async with SpotifyStreamAPI(api_key=api_key) as c2:
                with patch.object(c2, "search_tracks", new=AsyncMock(return_value=[])):
                    await c2.quick_download("zzz no such thing")


@pytest.mark.asyncio
async def test_download_playlist(api_key, tmp_path):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        page1 = {
            "items": [
                {"id": "t1", "type": "track", "name": "One", "available": True, "stream_url": "https://x/1",
                 "streams": [{"format": "OGG_VORBIS_160", "quality": "160", "url": "https://x/1"}]},
                {"id": "t2", "type": "track", "name": "Two", "available": False},
            ],
            "total": 3, "offset": 0, "limit": 50, "next_offset": None,
        }
        track_detail = {"id": "t1", "type": "track", "name": "One",
                        "stream_url": "https://x/1",
                        "streams": [{"format": "OGG_VORBIS_160", "quality": "160", "url": "https://x/1"}]}

        calls = []
        async def fake_request(method, endpoint, params=None):
            calls.append(endpoint)
            if endpoint.endswith("/tracks"):
                return page1
            return track_detail
        with patch.object(client, "_make_request", new=fake_request), \
             patch("ayyad_apis.spotify.core._download_file", new=AsyncMock(side_effect=lambda url, output_path=None, **kw: str(output_path))):
            res = await client.download_playlist("pl1", output_dir=tmp_path / "dl")
            assert res.total_requested == 2
            assert res.success_count == 1 and res.skipped == ["t2"]
            assert res.downloaded[0].endswith("01_t1.ogg")


@pytest.mark.asyncio
async def test_str_helpers(api_key):
    async with SpotifyStreamAPI(api_key=api_key) as client:
        track = SpotifyTrack(
            id="t", name="Song",
            artists=[SpotifyArtist(id="a", name="Artist One")],
            _api=client,
        )
        assert str(track) == "Artist One - Song"
        episode = SpotifyEpisode(id="e", name="Ep", show=SpotifyShow(id="s", name="Show"))
        assert str(episode) == "Show: Ep"
