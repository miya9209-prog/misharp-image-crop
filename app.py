# app.py
# -*- coding: utf-8 -*-

import base64
import io
import logging
import os
import re
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Set
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from PIL import Image, ImageFile
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ✅ OpenCV (사각 상품컷 오브젝트 감지용)
import cv2

# 큰 JPG 일부 로딩 이슈 완화
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -----------------------------
# 기본 설정
# -----------------------------
st.set_page_config(
    page_title="MISHARP 이미지 추출생성기",
    page_icon="🧩",
    layout="wide",
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)

REQUEST_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
    "Connection": "keep-alive",
}

WHITE_THR = 245  # 흰색 판정 임계값
EDGE_WHITE_STRIP_MIN_PX = 5  # ✅ 5px 이상 흰줄은 여백으로 처리
MAX_DOWNLOAD_IMAGES = 40
MAX_IMAGE_BYTES = 25 * 1024 * 1024
HTTP_TIMEOUT = (10, 40)  # (연결, 응답) 초 — 해외 서버(스트림릿 클라우드)에서 느릴 때 대비
DOWNLOAD_WORKERS = 6

# 스트림릿 클라우드 'Manage app → Logs'에서 실패 원인을 볼 수 있도록 stdout 로그
logger = logging.getLogger("misharp_crop")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


def _make_http_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=2,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=DOWNLOAD_WORKERS * 2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update(REQUEST_HEADERS)
    return s


HTTP = _make_http_session()


# -----------------------------
# 카페24 Front API (공식 통로)
# 스트림릿(해외 서버)은 카페24 '로봇 확인' 화면에 막히므로, 키가 설정되어 있으면 API로 상세 HTML을 받아옵니다.
# 키는 스트림릿 Settings → Secrets 에만 넣습니다 (코드/깃허브에 절대 넣지 않음).
#   CAFE24_MALL_ID = "miyawa"
#   CAFE24_CLIENT_ID = "..."
#   CAFE24_FRONT_API_KEY = "..."
# 문서: https://apidocs.cafe24.com/docs/front/get-products-by-product-no
# -----------------------------
CAFE24_API_VERSION = "2026-09-01"


def _get_secret(name: str, default: str = "") -> str:
    val = None
    try:
        val = st.secrets.get(name)
    except Exception:
        val = None
    return str(val or os.environ.get(name) or default).strip()


def cafe24_api_config() -> Optional[Tuple[str, str, str]]:
    client_id = _get_secret("CAFE24_CLIENT_ID")
    front_key = _get_secret("CAFE24_FRONT_API_KEY")
    mall_id = _get_secret("CAFE24_MALL_ID", "miyawa")
    if client_id and front_key and mall_id:
        return mall_id, client_id, front_key
    return None


def cafe24_api_get(path: str, params: Optional[dict] = None) -> dict:
    cfg = cafe24_api_config()
    if not cfg:
        raise RuntimeError("카페24 API 키가 설정되지 않음")
    mall_id, client_id, front_key = cfg
    token = base64.b64encode(f"{client_id}:{front_key}".encode("utf-8")).decode("ascii")
    r = HTTP.get(
        f"https://{mall_id}.cafe24api.com/api/v2{path}",
        params=params,
        headers={
            "Authorization": f"Basic {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Cafe24-Api-Version": CAFE24_API_VERSION,
        },
        timeout=HTTP_TIMEOUT,
    )
    if r.status_code >= 400:
        msg = ""
        try:
            err = r.json().get("error", {})
            msg = err.get("message", "") if isinstance(err, dict) else str(err)
        except Exception:
            pass
        raise RuntimeError(f"카페24 API 오류 HTTP {r.status_code} {msg}".strip())
    return r.json()


def cafe24_fetch_description_html(product_no: str) -> str:
    data = cafe24_api_get(f"/products/{product_no}")
    product = data.get("product") or {}
    desc = product.get("description") or product.get("mobile_description") or ""
    if not desc.strip():
        return ""
    # 상품 상세 영역(#prdDetail)과 같은 구조로 감싸서 기존 이미지 선별 로직을 그대로 사용
    return f'<div id="prdDetail">{desc}</div>'


def cafe24_fetch_category_product_nos(category_no: str, display_group: int = 1, max_items: int = 2000) -> List[str]:
    nos: List[str] = []
    offset = 0
    while offset <= 8000 and len(nos) < max_items:
        data = cafe24_api_get(
            f"/categories/{category_no}/products",
            params={"display_group": display_group, "limit": 100, "offset": offset},
        )
        products = data.get("products") or []
        for p in products:
            no = str(p.get("product_no") or "").strip()
            if no and no not in nos:
                nos.append(no)
        if len(products) < 100:
            break
        offset += 100
    return nos


# -----------------------------
# 데이터 구조
# -----------------------------
@dataclass
class CutItem:
    idx: int
    pil: Image.Image
    excluded_auto: bool = False
    excluded_manual: bool = False
    reason: str = ""


# -----------------------------
# 유틸
# -----------------------------
def safe_filename(name: str) -> str:
    name = (name or "").strip()
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name[:120] if len(name) > 120 else name


def pil_to_bytes_jpg(img: Image.Image, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def make_download_zip(files: List[Tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, data in files:
            zf.writestr(fname, data)
    return buf.getvalue()


def center_crop_to_aspect(img: Image.Image, target_aspect: float) -> Image.Image:
    """왜곡 없이 가운데 기준으로 비율 맞추기(잘라내기)."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img

    cur_aspect = w / float(h)
    if abs(cur_aspect - target_aspect) < 1e-6:
        return img

    if cur_aspect > target_aspect:
        new_w = int(round(h * target_aspect))
        new_w = max(1, min(new_w, w))
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))

    new_h = int(round(w / target_aspect))
    new_h = max(1, min(new_h, h))
    top = (h - new_h) // 2
    return img.crop((0, top, w, top + new_h))


# -----------------------------
# ✅ 5px 이상 흰줄 제거 (상/하/좌/우)
# -----------------------------
def _is_row_white(arr_rgb: np.ndarray, y: int, thr: int = WHITE_THR, ratio: float = 0.995) -> bool:
    row = arr_rgb[y, :, :]
    white = (row[:, 0] >= thr) & (row[:, 1] >= thr) & (row[:, 2] >= thr)
    return float(white.mean()) >= ratio



def _is_col_white(arr_rgb: np.ndarray, x: int, thr: int = WHITE_THR, ratio: float = 0.995) -> bool:
    col = arr_rgb[:, x, :]
    white = (col[:, 0] >= thr) & (col[:, 1] >= thr) & (col[:, 2] >= thr)
    return float(white.mean()) >= ratio



def trim_edge_white_strips(img: Image.Image, thr: int = WHITE_THR, min_strip: int = EDGE_WHITE_STRIP_MIN_PX) -> Image.Image:
    """가장자리(상/하/좌/우)에서 '연속된 흰줄'이 min_strip px 이상이면 그 구간을 잘라냄."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]

    top = 0
    while top < h and _is_row_white(arr, top, thr=thr):
        top += 1
    if top < min_strip:
        top = 0

    bottom = h - 1
    while bottom >= 0 and _is_row_white(arr, bottom, thr=thr):
        bottom -= 1
    bottom_cut = h - 1 - bottom
    if bottom_cut < min_strip:
        bottom = h - 1

    left = 0
    while left < w and _is_col_white(arr, left, thr=thr):
        left += 1
    if left < min_strip:
        left = 0

    right = w - 1
    while right >= 0 and _is_col_white(arr, right, thr=thr):
        right -= 1
    right_cut = w - 1 - right
    if right_cut < min_strip:
        right = w - 1

    if right - left < 10 or bottom - top < 10:
        return img

    return img.crop((left, top, right + 1, bottom + 1))



def trim_white_margin_tight(img: Image.Image, thr: int = WHITE_THR) -> Image.Image:
    """흰 배경 여백 제거(타이트). pad=0 느낌으로 최대한 여백 없이."""
    if img.mode != "RGB":
        img = img.convert("RGB")

    arr = np.array(img)
    is_white = (arr[:, :, 0] >= thr) & (arr[:, :, 1] >= thr) & (arr[:, :, 2] >= thr)
    non_white = ~is_white

    if not np.any(non_white):
        return img

    ys, xs = np.where(non_white)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    out = img.crop((x0, y0, x1 + 1, y1 + 1))
    out = trim_edge_white_strips(out, thr=thr, min_strip=EDGE_WHITE_STRIP_MIN_PX)
    return out


# -----------------------------
# ✅ 사각 "상품컷 오브젝트" 감지 → 각각 잘라내기
# -----------------------------
def detect_rect_photo_boxes(img: Image.Image) -> List[Tuple[int, int, int, int]]:
    """
    흰 배경 기반 상세페이지에서 '사진(사각 오브젝트)'로 보이는 영역을 검출.
    반환: (x0,y0,x1,y1) 리스트
    """
    if img.mode != "RGB":
        img = img.convert("RGB")

    arr = np.array(img)
    h, w = arr.shape[:2]

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    _, bin_inv = cv2.threshold(gray, WHITE_THR, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((5, 5), np.uint8)
    bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, kernel, iterations=2)
    bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(bin_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    min_area = max(200 * 200, int((w * h) * 0.01))
    max_area = int((w * h) * 0.98)

    for cnt in contours:
        x, y, ww, hh = cv2.boundingRect(cnt)
        area = ww * hh
        if area < min_area or area > max_area:
            continue
        if ww < 220 or hh < 220:
            continue

        pad = 2
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + ww + pad)
        y1 = min(h, y + hh + pad)
        boxes.append((x0, y0, x1, y1))

    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))

    filtered: List[Tuple[int, int, int, int]] = []
    for b in boxes:
        x0, y0, x1, y1 = b
        keep = True
        for bb in filtered:
            xx0, yy0, xx1, yy1 = bb
            if x0 >= xx0 and y0 >= yy0 and x1 <= xx1 and y1 <= yy1:
                keep = False
                break
        if keep:
            filtered.append(b)

    return filtered



def split_into_photo_objects(img: Image.Image) -> List[Image.Image]:
    """
    입력 이미지(롱 세그먼트 포함)에서 '사각 상품컷 오브젝트'를 모두 찾아
    각각 여백 없이 잘라 반환.
    - 감지가 안 되면: 원본(여백 제거) 1장 반환
    """
    base = trim_edge_white_strips(img, thr=WHITE_THR, min_strip=EDGE_WHITE_STRIP_MIN_PX)
    boxes = detect_rect_photo_boxes(base)

    if not boxes:
        only = trim_white_margin_tight(base, thr=WHITE_THR)
        return [only]

    out: List[Image.Image] = []
    for (x0, y0, x1, y1) in boxes:
        crop = base.crop((x0, y0, x1, y1))
        crop = trim_white_margin_tight(crop, thr=WHITE_THR)
        if crop.size[0] < 300 or crop.size[1] < 240:
            continue
        out.append(crop)

    if len(out) == 0:
        only = trim_white_margin_tight(base, thr=WHITE_THR)
        return [only]

    return out


# -----------------------------
# 긴 상세페이지(롱 이미지) 대략 분할(가로줄 여백 기준) + 각 구간에서 오브젝트 추출
# -----------------------------
def row_nonwhite_ratio(arr_rgb: np.ndarray, white_thr: int = WHITE_THR) -> np.ndarray:
    is_white = (arr_rgb[:, :, 0] >= white_thr) & (arr_rgb[:, :, 1] >= white_thr) & (arr_rgb[:, :, 2] >= white_thr)
    non_white = ~is_white
    return non_white.mean(axis=1).astype(np.float32)



def smooth_1d(x: np.ndarray, k: int = 31) -> np.ndarray:
    if k <= 1:
        return x
    k = int(k)
    k = k if k % 2 == 1 else k + 1
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / k
    return np.convolve(xp, kernel, mode="valid")



def find_separator_gaps(ratio: np.ndarray, gap_thr: float = 0.006, min_gap: int = 20) -> List[Tuple[int, int]]:
    low = ratio <= gap_thr
    gaps = []
    start = None
    for i, v in enumerate(low):
        if v and start is None:
            start = i
        elif (not v) and start is not None:
            end = i - 1
            if end - start + 1 >= min_gap:
                gaps.append((start, end))
            start = None
    if start is not None:
        end = len(low) - 1
        if end - start + 1 >= min_gap:
            gaps.append((start, end))
    return gaps



def segment_long_detail_image(img: Image.Image) -> List[Image.Image]:
    """
    1) 롱 이미지를 흰 여백 구간 기준으로 큰 덩어리로 분리
    2) 각 덩어리에서 '사각 상품컷 오브젝트'를 모두 찾아 각각 저장
    """
    if img.mode != "RGB":
        img = img.convert("RGB")

    img = trim_edge_white_strips(img, thr=WHITE_THR, min_strip=EDGE_WHITE_STRIP_MIN_PX)

    arr = np.array(img)
    r = row_nonwhite_ratio(arr, white_thr=WHITE_THR)
    r = smooth_1d(r, k=31)

    gaps = find_separator_gaps(r, gap_thr=0.006, min_gap=20)

    h = arr.shape[0]
    cuts = []
    prev_end = -1
    for (g0, g1) in gaps:
        seg_top = prev_end + 1
        seg_bot = g0 - 1
        if seg_bot - seg_top + 1 >= 120:
            cuts.append((seg_top, seg_bot))
        prev_end = g1

    if prev_end < h - 1:
        seg_top = prev_end + 1
        seg_bot = h - 1
        if seg_bot - seg_top + 1 >= 120:
            cuts.append((seg_top, seg_bot))

    out: List[Image.Image] = []
    w = img.size[0]
    for (t, b) in cuts:
        seg = img.crop((0, t, w, b + 1))
        seg = trim_edge_white_strips(seg, thr=WHITE_THR, min_strip=EDGE_WHITE_STRIP_MIN_PX)

        objs = split_into_photo_objects(seg)
        for o in objs:
            if o.size[1] < 220 or o.size[0] < 300:
                continue
            out.append(o)

    return out


# -----------------------------
# 텍스트/로고 자동 제외(기존 로직 유지, 입력은 더 타이트해진 컷 기준)
# -----------------------------
def looks_like_text_card(img: Image.Image) -> Tuple[bool, str]:
    if img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size
    arr = np.array(img).astype(np.uint8)

    white = (arr[:, :, 0] >= WHITE_THR) & (arr[:, :, 1] >= WHITE_THR) & (arr[:, :, 2] >= WHITE_THR)
    white_ratio = float(white.mean())

    gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
    dark_ratio = float((gray < 80).mean())

    std = float(arr.reshape(-1, 3).std(axis=0).mean())

    if h < 220 and white_ratio > 0.75 and dark_ratio > 0.002:
        return True, "텍스트 안내(얇은 띠)로 추정"

    if white_ratio > 0.70 and 0.002 < dark_ratio < 0.18 and std < 35:
        return True, "텍스트/타이틀 컷으로 추정"

    if (h < 500 and w < 900) and white_ratio > 0.40 and dark_ratio < 0.10:
        return True, "아이콘/로고성 이미지로 추정"

    return False, ""



def apply_crop_mode(img: Image.Image, mode: str) -> Image.Image:
    """4가지 자르기 모드 적용."""
    base = trim_white_margin_tight(img, thr=WHITE_THR)

    if mode == "이미지 그대로 자르기":
        return base

    if mode == "인스타그램 피드 규격(4:5)":
        out = center_crop_to_aspect(base, 4 / 5)
        return out.resize((1080, 1350), Image.LANCZOS)

    if mode == "정방형(1:1)":
        out = center_crop_to_aspect(base, 1.0)
        return out.resize((1080, 1080), Image.LANCZOS)

    if mode == "숏폼규격(900x1600)":
        out = center_crop_to_aspect(base, 900 / 1600)
        return out.resize((900, 1600), Image.LANCZOS)

    return base


# -----------------------------
# URL에서 "본문 상세이미지" 후보만 찾기
# -----------------------------
def normalize_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return url
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    return url





def split_input_urls(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"[\n\r,;\t ]+", text.strip())
    return [normalize_url(x) for x in parts if x.strip()]


def extract_product_urls_from_html(base_url: str, html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    found: List[str] = []

    for a in soup.select("a[href]"):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        full = absolutize(base_url, href)
        low = full.lower()
        if "/product/detail.html" in low and "product_no=" in low:
            found.append(full)

    cleaned = []
    seen: Set[str] = set()
    for u in found:
        m = re.search(r"product_no=(\d+)", u)
        if not m:
            continue
        key = m.group(1)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(u)
    return cleaned


def extract_category_pagination_urls(base_url: str, html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    urls: List[str] = []
    for a in soup.select("a[href]"):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        full = absolutize(base_url, href)
        low = full.lower()
        if "cate_no=" in low and ("page=" in low or "sort_method" in low or "/product/list.html" in low):
            urls.append(full)
    out = []
    seen = set()
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def fetch_product_urls_from_category_url(category_url: str, max_pages: int = 30) -> List[str]:
    category_url = normalize_url(category_url)

    # 카페24 API가 설정되어 있으면 공식 API로 상품 목록 조회 (로봇 확인 화면 영향 없음)
    m_cate = re.search(r"cate_no=(\d+)", category_url)
    if cafe24_api_config() and m_cate:
        m_grp = re.search(r"display_group=([123])", category_url)
        group = int(m_grp.group(1)) if m_grp else 1
        parts = urlsplit(category_url)
        try:
            nos = cafe24_fetch_category_product_nos(m_cate.group(1), display_group=group)
            if nos:
                return [
                    f"{parts.scheme}://{parts.netloc}/product/detail.html?product_no={no}&cate_no={m_cate.group(1)}&display_group={group}"
                    for no in nos
                ]
        except Exception:
            logger.exception("카페24 API 카테고리 조회 실패 — 페이지 방식으로 재시도 %s", category_url)

    first_html = fetch_html(category_url)

    page_urls = [category_url]
    for u in extract_category_pagination_urls(category_url, first_html):
        if u not in page_urls:
            page_urls.append(u)

    product_urls: List[str] = []
    seen_products: Set[str] = set()
    seen_pages: Set[str] = set()

    for page_url in page_urls[:max_pages]:
        if page_url in seen_pages:
            continue
        seen_pages.add(page_url)

        html = first_html if page_url == category_url else fetch_html(page_url)
        for u in extract_product_urls_from_html(page_url, html):
            m = re.search(r"product_no=(\d+)", u)
            key = m.group(1) if m else u
            if key in seen_products:
                continue
            seen_products.add(key)
            product_urls.append(u)

        more_pages = extract_category_pagination_urls(page_url, html)
        for u in more_pages:
            if u not in page_urls and len(page_urls) < max_pages:
                page_urls.append(u)

    return product_urls


def fetch_detail_images_from_multiple_product_urls(product_urls: List[str]) -> Tuple[List[Image.Image], List[str]]:
    all_images: List[Image.Image] = []
    failed_urls: List[str] = []
    for u in product_urls:
        try:
            imgs = fetch_detail_images_from_product_url(u)
            if imgs:
                all_images.extend(imgs)
            else:
                failed_urls.append(u)
        except Exception:
            failed_urls.append(u)
    return all_images, failed_urls
def _alternate_host_urls(url: str) -> List[str]:
    """misharp.co.kr <-> www.misharp.co.kr 처럼 같은 쇼핑몰의 다른 주소로도 재시도."""
    parts = urlsplit(url)
    host = parts.netloc
    alt_hosts = []
    if host.startswith("www."):
        alt_hosts.append(host[4:])
    elif host.startswith("m."):
        alt_hosts += [host[2:], "www." + host[2:]]
    else:
        alt_hosts.append("www." + host)
    return [urlunsplit((parts.scheme or "https", h, parts.path, parts.query, parts.fragment)) for h in alt_hosts]


def fetch_html(url: str, timeout=HTTP_TIMEOUT) -> str:
    errors: List[str] = []
    for target in [url] + _alternate_host_urls(url):
        try:
            r = HTTP.get(target, timeout=timeout)
            if r.status_code >= 400:
                errors.append(f"{target} → HTTP {r.status_code}")
                continue
            # 카페24 페이지 인코딩 오판 방지
            if not r.encoding or r.encoding.lower() == "iso-8859-1":
                r.encoding = r.apparent_encoding or "utf-8"
            return r.text
        except requests.RequestException as e:
            errors.append(f"{target} → {type(e).__name__}: {e}")
    raise RuntimeError("HTML 요청 실패: " + " | ".join(errors))



def is_image_url(u: str) -> bool:
    u_low = u.lower()
    return any(ext in u_low for ext in [".jpg", ".jpeg", ".png", ".webp", ".gif"])



def absolutize(base_url: str, src: str) -> str:
    src = (src or "").strip()
    if src.startswith("//"):
        return "https:" + src
    if src.startswith("http://") or src.startswith("https://"):
        return src
    if src.startswith("/"):
        m = re.match(r"^(https?://[^/]+)", base_url)
        return (m.group(1) if m else base_url.rstrip("/")) + src
    return base_url.rstrip("/") + "/" + src.lstrip("/")



def pick_body_image_urls_from_html(product_url: str, html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")

    selectors = [
        "#prdDetail", "#prdDetailContent", "#prdDetailCont",
        "#productDetail", "#product_detail", "#contents",
        ".prdDetail", ".prdDetailContent", ".productDetail",
        "#tabProductDetail", "#tabDetail",
        "div[id*='prdDetail']", "div[class*='prdDetail']",
    ]

    img_urls: List[str] = []
    for sel in selectors:
        node = soup.select_one(sel)
        if not node:
            continue
        for img in node.select("img"):
            src = img.get("src") or img.get("data-src") or img.get("ec-data-src")
            if not src:
                continue
            src = absolutize(product_url, src)
            if is_image_url(src):
                img_urls.append(src)

    img_urls = list(dict.fromkeys(img_urls))

    if not img_urls:
        tmp = []
        for img in soup.select("img"):
            src = img.get("src") or img.get("data-src") or img.get("ec-data-src")
            if not src:
                continue
            src = absolutize(product_url, src)
            if not is_image_url(src):
                continue

            s_low = src.lower()
            if any(k in s_low for k in ["icon", "logo", "sprite", "common", "btn", "banner"]):
                continue
            tmp.append(src)
        img_urls = list(dict.fromkeys(tmp))

    return img_urls[:MAX_DOWNLOAD_IMAGES]



def download_image_with_reason(url: str, referer: str = "", timeout=HTTP_TIMEOUT) -> Tuple[Optional[Image.Image], str]:
    headers = {"Referer": referer} if referer else None
    last = "알 수 없는 오류"
    for target in [url] + _alternate_host_urls(url):
        try:
            r = HTTP.get(target, headers=headers, timeout=timeout)
            if r.status_code >= 400:
                last = f"HTTP {r.status_code}"
                continue
            if len(r.content) > MAX_IMAGE_BYTES:
                return None, "용량 초과"
            img = Image.open(io.BytesIO(r.content))
            return img.convert("RGB"), ""
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
    return None, last


def download_image(url: str, timeout=HTTP_TIMEOUT) -> Optional[Image.Image]:
    return download_image_with_reason(url, timeout=timeout)[0]


def _page_title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html or "", re.I | re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip()[:80] if m else ""


def fetch_detail_images_from_product_url(product_url: str, diag: Optional[Dict[str, str]] = None) -> List[Image.Image]:
    """diag 딕셔너리를 넘기면 실패 원인(reason)을 기록합니다."""
    html = ""
    api_err = ""
    m_no = re.search(r"product_no=(\d+)", product_url) or re.search(r"/product/[^/]+/(\d+)", product_url)
    if cafe24_api_config() and m_no:
        try:
            html = cafe24_fetch_description_html(m_no.group(1))
            if not html:
                api_err = "카페24 API: 상세설명(description)이 비어 있음"
        except Exception as e:
            api_err = str(e)
            logger.warning("카페24 API 상세 조회 실패 %s — %s", product_url, api_err)

    if not html:
        try:
            html = fetch_html(product_url)
        except Exception as e:
            raise RuntimeError(f"{api_err} / {e}" if api_err else str(e)) from e

    candidates = pick_body_image_urls_from_html(product_url, html)
    if not candidates:
        if diag is not None:
            if "cc-challenge" in html or "turnstile" in html or "잠시 접속이 제한" in html:
                diag["reason"] = "카페24 보안(로봇 확인 화면)이 이 서버의 상품페이지 접속을 막음"
                diag["reason"] += f" / {api_err}" if api_err else " / 카페24 API 키 미설정"
            else:
                diag["reason"] = (
                    f"페이지는 열렸지만 이미지 주소를 찾지 못함 (HTML {len(html):,}자, 제목: '{_page_title(html)}')"
                )
        return []

    # 병렬 다운로드 (순서 유지) — 해외 서버에서 순차 다운로드 시 오래 걸리는 문제 완화
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        results = list(ex.map(lambda u: download_image_with_reason(u, referer=product_url), candidates))

    downloaded: List[Image.Image] = [im for im, _ in results if im is not None]
    if not downloaded:
        if diag is not None:
            errs = [f"{u.rsplit('/', 1)[-1]}: {why}" for u, (_, why) in zip(candidates, results)][:3]
            diag["reason"] = f"이미지 {len(candidates)}개 다운로드 모두 실패 ({' / '.join(errs)})"
        return []

    long_imgs = []
    for im in downloaded:
        w, h = im.size
        if h > w * 2 and h > 2000:
            long_imgs.append(im)

    if not long_imgs:
        big_imgs = []
        for im in downloaded:
            w, h = im.size
            if min(w, h) >= 700 and (h >= 900 or w >= 900):
                big_imgs.append(im)
        long_imgs = big_imgs[:30]

    if not long_imgs and diag is not None:
        sizes = ", ".join(f"{im.size[0]}x{im.size[1]}" for im in downloaded[:5])
        diag["reason"] = f"이미지 {len(downloaded)}개를 받았지만 상세이미지 크기 조건에 맞는 것이 없음 ({sizes})"
    return long_imgs



def guess_base_name_from_url(url: str) -> str:
    m = re.search(r"product_no=(\d+)", url)
    if m:
        return f"product_{m.group(1)}"
    base = re.sub(r"[?#].*$", "", url).rstrip("/").split("/")[-1]
    return safe_filename(base or "misharp_detail")


# -----------------------------
# 컷 생성 파이프라인
# -----------------------------
def build_items_from_sources(source_images: List[Image.Image], auto_exclude_text: bool = True) -> List[CutItem]:
    all_items: List[CutItem] = []
    global_idx = 1

    for img in source_images:
        w, h = img.size

        if h > w * 2 and h > 2000:
            extracted = segment_long_detail_image(img)
        else:
            extracted = split_into_photo_objects(img)

        for cut in extracted:
            cut = trim_white_margin_tight(cut, thr=WHITE_THR)

            ex = False
            reason = ""
            if auto_exclude_text:
                ex, reason = looks_like_text_card(cut)

            all_items.append(CutItem(idx=global_idx, pil=cut, excluded_auto=ex, reason=reason))
            global_idx += 1

    for it in all_items:
        ww, hh = it.pil.size
        if ww < 300 or hh < 240:
            it.excluded_auto = True
            it.reason = it.reason or "너무 작은 이미지(조각)로 제외"

    return all_items


def build_items_from_product_urls_incremental(
    product_urls: List[str],
    auto_exclude_text: bool = True,
    progress_bar=None,
    progress_text=None,
) -> Tuple[List[CutItem], List[str]]:
    """상품 URL들을 한 번에 원본 이미지로 쌓지 않고, 1개씩 처리해서 메모리 사용량을 줄입니다."""
    all_items: List[CutItem] = []
    failed_urls: List[str] = []
    failed_reasons: Dict[str, str] = {}
    global_idx = 1
    total = max(1, len(product_urls))

    for i, u in enumerate(product_urls, start=1):
        if progress_bar is not None:
            progress_bar.progress(min(i / total, 1.0))
        if progress_text is not None:
            progress_text.text(f"상품 처리 중... {i}/{total}")

        try:
            diag: Dict[str, str] = {}
            source_images = fetch_detail_images_from_product_url(u, diag=diag)
            if not source_images:
                failed_urls.append(u)
                failed_reasons[u] = diag.get("reason", "상세이미지 없음")
                logger.warning("이미지 추출 실패 %s — %s", u, failed_reasons[u])
                continue

            for img in source_images:
                w, h = img.size
                try:
                    extracted = segment_long_detail_image(img) if (h > w * 2 and h > 2000) else split_into_photo_objects(img)
                except Exception:
                    # 한 장 분석 실패로 상품 전체가 실패하지 않도록 원본을 그대로 후보로 사용
                    logger.exception("이미지 분할 실패 (원본 사용) %s", u)
                    extracted = [img]

                for cut in extracted:
                    cut = trim_white_margin_tight(cut, thr=WHITE_THR)
                    ex = False
                    reason = ""
                    if auto_exclude_text:
                        ex, reason = looks_like_text_card(cut)

                    ww, hh = cut.size
                    if ww < 300 or hh < 240:
                        ex = True
                        reason = reason or "너무 작은 이미지(조각)로 제외"

                    all_items.append(CutItem(idx=global_idx, pil=cut, excluded_auto=ex, reason=reason))
                    global_idx += 1
        except Exception as e:
            failed_urls.append(u)
            failed_reasons[u] = f"{type(e).__name__}: {e}"
            logger.exception("상품 처리 중 오류 %s", u)

    if progress_bar is not None:
        progress_bar.progress(1.0)
    if progress_text is not None:
        progress_text.text(f"상품 처리 완료: {len(product_urls)}개 URL 확인")

    try:
        st.session_state["last_failed_reasons"] = failed_reasons
    except Exception:
        pass
    return all_items, failed_urls


def show_extract_failure(title: str) -> None:
    """추출 실패 시 원인 + 해결 방법을 한국어로 표시."""
    reasons: Dict[str, str] = st.session_state.get("last_failed_reasons", {}) or {}
    joined = " ".join(reasons.values())
    if "카페24 API 오류 HTTP 401" in joined:
        hint = "카페24 API 키가 맞지 않아요. 스트림릿 Settings → Secrets 의 CAFE24_CLIENT_ID / CAFE24_FRONT_API_KEY 값을 카페24 개발자센터의 값과 똑같이 다시 넣어 주세요."
    elif "카페24 API 오류 HTTP 403" in joined:
        hint = "카페24 앱에 '상품 읽기' 권한이 없어요. 카페24 개발자센터 → 내 앱 → 권한(Scope)에서 상품(Product) 읽기 권한을 켜 주세요."
    elif "카페24 API 오류" in joined:
        hint = "카페24 API 호출이 실패했어요. 잠시 후 다시 시도하고, 계속되면 아래 원인을 캡처해 알려주세요."
    elif "카페24 보안" in joined and "API 키 미설정" in joined:
        hint = (
            "카페24가 스트림릿 서버(해외)를 로봇으로 보고 상품페이지를 막았어요. "
            "스트림릿 Settings → Secrets 에 카페24 API 키를 넣으면 공식 통로로 가져와서 해결돼요."
        )
    elif "카페24 보안" in joined:
        hint = (
            "카페24가 스트림릿 서버(해외)를 로봇으로 보고 상품페이지를 막았어요. "
            "이 경우 URL 방식은 스트림릿에서 동작하지 않습니다. "
            "① 내 PC에서 앱을 실행하면 URL 방식 그대로 쓸 수 있어요. "
            "② 또는 '상세페이지 JPG 업로드' 방식을 이용해 주세요."
        )
    elif "HTTP 403" in joined or "HTTP 401" in joined:
        hint = "쇼핑몰 서버가 앱 서버의 접속을 막고 있어요(해외 IP/보안 차단). 카페24 관리자 → 보안 설정에서 해외 접속 차단을 확인하거나, '상세페이지 JPG 업로드' 방식을 이용해 주세요."
    elif "Timeout" in joined or "ConnectionError" in joined or "HTML 요청 실패" in joined:
        hint = "쇼핑몰 서버 응답이 없거나 너무 느렸어요. 잠시 후 다시 시도하고, 계속되면 '상세페이지 JPG 업로드' 방식을 이용해 주세요."
    elif "이미지 주소를 찾지 못함" in joined:
        hint = "상품 페이지 구조가 바뀌었거나 차단/점검 페이지가 열렸을 수 있어요. URL이 맞는지 브라우저에서 확인해 주세요."
    else:
        hint = "URL이 실제 상품 상세페이지인지 확인 후 다시 시도해 주세요. 계속되면 '상세페이지 JPG 업로드' 방식을 이용해 주세요."
    st.error(f"{title}\n\n해결 방법: {hint}")
    if reasons:
        with st.expander("실패 원인 자세히 보기", expanded=True):
            st.code("\n".join(f"{u}\n  → {r}" for u, r in list(reasons.items())[:20]), wrap_lines=True)


# -----------------------------
# UI 스타일
# -----------------------------
st.markdown(
    """
<style>
.block-container { padding-top: 2.2rem; padding-bottom: 2.6rem; max-width: 1280px; }
h1 { margin-top: 0 !important; letter-spacing: -0.3px; }
h2 { margin-top: 1.4rem; letter-spacing: -0.2px; }
p, label, div, span { letter-spacing: -0.1px; }
.card { border: 1px solid rgba(0,0,0,0.08); border-radius: 16px; padding: 16px; background: rgba(255,255,255,0.02); }
.hr { height: 1px; background: rgba(255,255,255,0.10); margin: 18px 0; }
.small-note { font-size: 12px; opacity: 0.72; line-height: 1.6; }
.footer-note { font-size: 11px; opacity: 0.72; line-height: 1.65; padding-top: 18px; }
.stButton button { padding: 0.8rem 1rem; border-radius: 14px; }
</style>
""",
    unsafe_allow_html=True,
)

st.title("🧩 MISHARP 이미지 추출생성기")
st.caption("MISHARP IMAGE GENERATOR V1")

st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

# -----------------------------
# 1) 입력
# -----------------------------
st.subheader("1) 입력")
colA, colB = st.columns([1.25, 1])

with colA:
    input_type = st.radio("입력 선택", ["상품 URL", "카테고리 URL", "상세페이지 JPG 업로드"], horizontal=True)

    product_url_text = ""
    category_url = ""
    uploaded_files = None
    max_target_products = 200

    if input_type == "상품 URL":
        product_url_text = st.text_area(
            "미샵 상품 URL (여러 개 입력 가능)",
            placeholder="https://misharp.co.kr/product/detail.html?product_no=11111\nhttps://misharp.co.kr/product/detail.html?product_no=22222",
            height=140,
        )
        st.markdown(
            '<div class="small-note">※ 줄바꿈으로 여러 상품 URL을 한 번에 넣을 수 있습니다. 각 상품 상세 HTML에서 <b>본문 상세이미지 후보만</b> 선별해 처리합니다.</div>',
            unsafe_allow_html=True,
        )
    elif input_type == "카테고리 URL":
        category_url = st.text_input(
            "미샵 카테고리 URL",
            placeholder="https://misharp.co.kr/product/list.html?cate_no=XXX",
        )
        st.markdown(
            '<div class="small-note">※ 카테고리 URL 입력 시: 해당 카테고리 페이지의 상품 URL을 모아 <b>카테고리 내 모든 상품을 순차 처리</b>합니다.</div>',
            unsafe_allow_html=True,
        )
    else:
        uploaded_files = st.file_uploader(
            "상세페이지 JPG 업로드 (여러 장 가능)",
            type=["jpg", "jpeg"],
            accept_multiple_files=True,
            help="긴 상세페이지 이미지 1장 또는 여러 장을 올릴 수 있습니다.",
        )

    if input_type in ["상품 URL", "카테고리 URL"]:
        max_target_products = st.number_input(
            "최대 처리 상품 수",
            min_value=1,
            max_value=500,
            value=200,
            step=10,
            help="카테고리 전체가 매우 클 때 앱이 무거워지는 것을 막기 위한 안전장치입니다. 상품 URL 여러 개 입력 시에도 동일하게 적용됩니다.",
        )

with colB:
    st.subheader("2) 자르기 옵션")
    crop_mode = st.selectbox(
        "자르기 모드",
        [
            "이미지 그대로 자르기",
            "인스타그램 피드 규격(4:5)",
            "정방형(1:1)",
            "숏폼규격(900x1600)",
        ],
        index=0,
    )

    auto_exclude_text = st.checkbox("텍스트/타이틀/로고 컷 자동 제외", value=True)
    debug_mode = st.checkbox("디버그 정보 표시", value=False)
    st.markdown(
        '<div class="small-note">※ 아래 3)에서 수동 체크로 제외/포함을 조정할 수 있습니다.</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

if cafe24_api_config():
    st.caption("🔗 카페24 API 연결됨 — 상품 URL·카테고리 URL을 카페24 공식 통로로 가져옵니다.")
else:
    st.caption("⚠️ 카페24 API 미설정 — 스트림릿(해외 서버)에서는 상품 URL이 카페24 보안에 막힐 수 있어요.")

run = st.button("✅ 본문 상품컷 추출하기", type="primary", use_container_width=True)

if run:
    try:
        with st.spinner("이미지 수집/분석 중..."):
            base_name = "misharp_detail"
            source_images: List[Image.Image] = []
            items: List[CutItem] = []

            if input_type == "상품 URL":
                product_urls = split_input_urls(product_url_text)
                if not product_urls:
                    st.error("상품 URL을 1개 이상 입력해 주세요.")
                    st.stop()

                if len(product_urls) > max_target_products:
                    product_urls = product_urls[:max_target_products]

                if len(product_urls) == 1:
                    base_name = guess_base_name_from_url(product_urls[0])
                else:
                    base_name = f"multi_{len(product_urls)}products"

                progress_bar = st.progress(0.0)
                progress_text = st.empty()
                items, failed_urls = build_items_from_product_urls_incremental(
                    product_urls,
                    auto_exclude_text=auto_exclude_text,
                    progress_bar=progress_bar,
                    progress_text=progress_text,
                )
                progress_text.empty()

                if not items:
                    show_extract_failure("입력한 상품 URL들에서 본문 상세이미지를 찾지 못했어요.")
                    st.stop()

                st.session_state["last_failed_urls"] = failed_urls
                st.session_state["last_input_url_count"] = len(product_urls)
                st.session_state["last_truncated_by_limit"] = False

            elif input_type == "카테고리 URL":
                category_url = normalize_url(category_url)
                if not category_url:
                    st.error("카테고리 URL을 입력해 주세요.")
                    st.stop()

                product_urls = fetch_product_urls_from_category_url(category_url)
                if not product_urls:
                    st.error("카테고리에서 상품 URL을 찾지 못했어요.")
                    st.stop()

                original_count = len(product_urls)
                truncated_by_limit = False
                if len(product_urls) > max_target_products:
                    product_urls = product_urls[:max_target_products]
                    truncated_by_limit = True

                base_name = f"category_{len(product_urls)}products"
                progress_bar = st.progress(0.0)
                progress_text = st.empty()
                items, failed_urls = build_items_from_product_urls_incremental(
                    product_urls,
                    auto_exclude_text=auto_exclude_text,
                    progress_bar=progress_bar,
                    progress_text=progress_text,
                )
                progress_text.empty()

                if not items:
                    show_extract_failure("카테고리 상품들에서 본문 상세이미지를 찾지 못했어요.")
                    st.stop()

                st.session_state["last_failed_urls"] = failed_urls
                st.session_state["last_input_url_count"] = len(product_urls)
                st.session_state["last_total_found_product_urls"] = original_count
                st.session_state["last_truncated_by_limit"] = truncated_by_limit

            else:
                if not uploaded_files or len(uploaded_files) == 0:
                    st.error("상세페이지 JPG를 1장 이상 업로드해 주세요.")
                    st.stop()

                first_name = uploaded_files[0].name
                base_name = safe_filename(re.sub(r"\.(jpg|jpeg)$", "", first_name, flags=re.I)) or "misharp_detail"

                for f in uploaded_files:
                    try:
                        im = Image.open(f).convert("RGB")
                        source_images.append(im)
                    except Exception:
                        continue

                if not source_images:
                    st.error("업로드한 파일을 이미지로 읽지 못했어요.")
                    st.stop()

            if input_type == "상세페이지 JPG 업로드":
                items = build_items_from_sources(source_images, auto_exclude_text=auto_exclude_text)

            if not items:
                st.error("추출 결과가 없습니다.")
                st.stop()

            st.session_state["cuts_base_name"] = base_name
            st.session_state["cuts_crop_mode"] = crop_mode
            st.session_state["cuts_items"] = items

            st.session_state.pop("dl_zip", None)
            st.session_state.pop("dl_zip_name", None)

        st.success(f"추출 완료! (총 {len(items)}개 후보) 아래 3)에서 미리보기/제외/다운로드를 진행하세요.")
        if input_type in ["상품 URL", "카테고리 URL"]:
            url_count = st.session_state.get("last_input_url_count", 0)
            failed_urls = st.session_state.get("last_failed_urls", [])
            st.info(f"처리 대상 상품 URL: {url_count}개 / 이미지 추출 실패 URL: {len(failed_urls)}개")
            if failed_urls and debug_mode:
                reasons = st.session_state.get("last_failed_reasons", {}) or {}
                st.code("\n".join(f"{u}\n  → {reasons.get(u, '')}" for u in failed_urls))

    except Exception as e:
        st.error(f"실행 중 오류가 발생했습니다: {e}")
        if debug_mode:
            st.code(traceback.format_exc())
        else:
            st.info("디버그 정보 표시를 켜고 다시 실행하면 상세 오류를 화면에서 바로 볼 수 있습니다.")

st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

# -----------------------------
# 3) 미리보기, 제외, 다운로드
# -----------------------------
st.subheader("3) 미리보기 · 제외 · 다운로드")

if "cuts_items" not in st.session_state:
    st.info("먼저 위에서 **‘본문 상품컷 추출하기’**를 실행해 주세요.")
else:
    base_name = st.session_state.get("cuts_base_name", "misharp_detail")
    crop_mode = st.session_state.get("cuts_crop_mode", "이미지 그대로 자르기")
    cuts: List[CutItem] = st.session_state.get("cuts_items", [])

    total = len(cuts)
    auto_ex = sum(1 for c in cuts if c.excluded_auto)

    st.markdown(
        f"""
<div class="card">
<b>현재 상태</b><br/>
- 추출 후보: <b>{total}개</b><br/>
- 자동 제외(텍스트/로고 추정): <b>{auto_ex}개</b><br/>
- 자르기 모드: <b>{crop_mode}</b><br/>
- 흰줄 처리: <b>{EDGE_WHITE_STRIP_MIN_PX}px 이상</b>은 여백으로 제거
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    st.write("### 제외할 컷 선택")
    st.caption("자동 제외가 오탐이면 체크를 해제하고, 빼고 싶은 컷은 체크하세요.")

    cols = st.columns(4)
    manual_key_prefix = f"manual_ex_{base_name}_{crop_mode}"

    for i, item in enumerate(cuts):
        col = cols[i % 4]
        key = f"{manual_key_prefix}_{item.idx}"

        if key not in st.session_state:
            st.session_state[key] = bool(item.excluded_auto)

        thumb = item.pil.copy()
        thumb.thumbnail((420, 420))

        with col:
            st.image(thumb, caption=f"#{item.idx} ({item.pil.size[0]}x{item.pil.size[1]})", use_container_width=True)

            label = "이 컷 제외"
            if item.excluded_auto and item.reason:
                label += f" (자동: {item.reason})"

            st.checkbox(label, key=key)

    for item in cuts:
        key = f"{manual_key_prefix}_{item.idx}"
        item.excluded_manual = bool(st.session_state.get(key, False))

    final_items = [c for c in cuts if not c.excluded_manual]

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    st.write("### 다운로드")
    st.caption("다운로드는 ‘최종 포함’된 컷만 생성합니다.")
    st.write(f"최종 포함: **{len(final_items)}개** / 제외: **{total - len(final_items)}개**")

    if len(final_items) == 0:
        st.warning("포함된 컷이 0개입니다. 제외 체크를 해제해 주세요.")
    else:
        col1, col2 = st.columns([1, 1])

        with col1:
            if st.button("📦 ZIP 만들기(전체)", use_container_width=True):
                with st.spinner("ZIP 생성 중..."):
                    files: List[Tuple[str, bytes]] = []
                    for n, it in enumerate(final_items, start=1):
                        out = apply_crop_mode(it.pil, crop_mode)
                        fname = f"{safe_filename(base_name)}_{n:03d}.jpg"
                        files.append((fname, pil_to_bytes_jpg(out, quality=95)))

                    zip_bytes = make_download_zip(files)
                    st.session_state["dl_zip"] = zip_bytes
                    st.session_state["dl_zip_name"] = f"{safe_filename(base_name)}_cuts.zip"

        with col2:
            out0 = apply_crop_mode(final_items[0].pil, crop_mode)
            st.download_button(
                "⬇️ 대표 1장 JPG 다운로드(첫 컷)",
                data=pil_to_bytes_jpg(out0, quality=95),
                file_name=f"{safe_filename(base_name)}_001.jpg",
                mime="image/jpeg",
                use_container_width=True,
                key=f"download_first_{base_name}_{crop_mode}",
            )

        if st.session_state.get("dl_zip"):
            st.download_button(
                "⬇️ ZIP 다운로드",
                data=st.session_state["dl_zip"],
                file_name=st.session_state.get("dl_zip_name", f"{safe_filename(base_name)}_cuts.zip"),
                mime="application/zip",
                use_container_width=True,
                key=f"download_zip_{base_name}_{crop_mode}",
            )

    st.markdown(
        """
<div class="footer-note">
<hr/>
<b>저작권 / 보안 안내</b><br/>
- (KR) 본 프로그램의 저작권은 <b>misharpcompany</b>에 있으며, 무단 복제·배포·사용을 금합니다.<br/>
- (KR) 본 프로그램은 <b>미샵컴퍼니 직원 전용</b>이며, 외부로 유출하거나 제3자에게 제공할 수 없습니다.<br/><br/>
- (EN) Copyright of this program belongs to <b>misharpcompany</b>. Unauthorized copying, distribution, or use is prohibited.<br/>
- (EN) This program is <b>for misharpcompany staff only</b> and must not be shared externally or provided to third parties.
</div>
""",
        unsafe_allow_html=True,
    )
