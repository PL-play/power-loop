from __future__ import annotations

import base64
import logging
import mimetypes
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .capabilities import ModelCapabilities

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment,misc]


logger = logging.getLogger(__name__)

MAX_PDF_TEXT_CHARS = 24_000
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20 MiB hard cap per local attachment
_NATIVE_IMAGE_MIMES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})


def _check_regular_file(path: Path, *, max_bytes: int | None = None) -> os.stat_result:
    limit = MAX_ATTACHMENT_BYTES if max_bytes is None else max_bytes
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError(f"attachment is not a regular file: {path.name}")
    if st.st_size > limit:
        raise OSError(f"attachment exceeds {limit} byte limit ({st.st_size} bytes): {path.name}")
    return st


@dataclass(frozen=True)
class AttachmentRef:
    path: str
    filename: str
    mime_type: str
    kind: str
    #: 宿主给的「怎么把这张图找回来」坐标，原样带进蒸馏与降级文案（例如宿主
    #: 提供的不透明资源引用）。空字符串 = 没有。
    ref: str = ""


@dataclass(frozen=True)
class PreparedAttachment:
    ref: AttachmentRef
    text_fallback: str = ""
    rendered_parts: tuple[dict[str, Any], ...] = ()
    strategy: str = "text"


#: 扩展名 → MIME 的**内置**兜底表。不能只靠 `mimetypes`：它读的是系统的 mime.types，
#: 不同镜像装的不一样。典型故障：宿主 Python 认得 `.webp`，
#: 生产容器里 `guess_type(".webp")` 返回 None → 落到 application/octet-stream →
#: 渲染层判定「这不是图片」抛 ModelCapabilityError → 重试耗尽 → 整个 run 降级终止。
#: agent 刚把配图处理成 webp、正要看一眼，会话就死在这里。本地全绿、生产炸掉的典型。
_EXT_MIME_FALLBACK = {
    ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff",
    ".avif": "image/avif", ".heic": "image/heic", ".heif": "image/heif", ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
}


def _guess_mime_type(path: Path) -> str:
    """文件的 MIME。系统表优先，认不出来再查内置表 —— 顺序不能反：
    系统表更全，内置表只补它在某些镜像里缺的那几个。"""
    mime_type, _ = mimetypes.guess_type(str(path))
    if not mime_type:
        mime_type = _EXT_MIME_FALLBACK.get(path.suffix.lower())
    return mime_type or "application/octet-stream"


def create_attachment_ref(path: str | Path, *, ref: str = "") -> dict[str, Any]:
    """``ref`` 是可选的回取坐标，会跟着这张图走到蒸馏与降级文案里——**换到看不了图的模型
    之后**，那行文本就是模型唯一能据以把原图找回来的东西。"""
    file_path = Path(path).expanduser().resolve()
    mime_type = _guess_mime_type(file_path)
    kind = "other"
    if mime_type.startswith("image/"):
        kind = "image"
    elif mime_type == "application/pdf":
        kind = "pdf"
    attachment = AttachmentRef(
        path=str(file_path),
        filename=file_path.name,
        mime_type=mime_type,
        kind=kind,
        ref=ref,
    )
    return attachment.__dict__.copy()


def extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            parts.append(str(block))
            continue

        block_type = block.get("type")
        if block_type == "text":
            parts.append(str(block.get("text") or ""))
            continue
        if block_type == "attachment":
            attachment = block.get("attachment") or {}
            filename = attachment.get("filename") or Path(str(attachment.get("path") or "attachment")).name
            parts.append(f"[Attached file: {filename}]")
            continue
        if "text" in block:
            parts.append(str(block.get("text") or ""))
    return "\n\n".join(part for part in parts if part).strip()


def _file_to_data_url(path: Path, mime_type: str) -> str:
    _check_regular_file(path)
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{payload}"


def _extract_pdf_text(path: Path) -> str:
    if PdfReader is None:
        return ""
    try:
        _check_regular_file(path)
    except OSError:
        return ""

    try:
        reader = PdfReader(str(path))
    except Exception:
        return ""

    pages: list[str] = []
    total_chars = 0
    try:
        page_list = list(reader.pages)  # an encrypted PDF raises here, not at open
    except Exception:
        return ""
    for index, page in enumerate(page_list, start=1):
        text = ""
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            block = f"[Page {index}]\n{text}"
            pages.append(block)
            total_chars += len(block) + 2
            if total_chars >= MAX_PDF_TEXT_CHARS:
                break

    return "\n\n".join(pages)[:MAX_PDF_TEXT_CHARS]


def _downscale_to_data_url(path: Path, mime_type: str, max_edge: int | None) -> str:
    """Data URL for ``path``, downscaled so its longest edge is at most ``max_edge``.

    A native-MIME file without EXIF rotation and already within the limit is streamed through
    UNTOUCHED — no decode, no re-encode — so the common case costs nothing. Non-native image
    formats (e.g. BMP/TIFF/HEIC) are transcoded to JPEG when Pillow can decode them, or raise
    ``OSError`` so the caller degrades to an explicit placeholder rather than causing HTTP 400.
    """
    _check_regular_file(path)
    needs_transcode = mime_type.lower() not in _NATIVE_IMAGE_MIMES
    if (not max_edge or max_edge <= 0) and not needs_transcode:
        return _file_to_data_url(path, mime_type)
    try:
        import io

        from PIL import Image, ImageOps
    except ImportError:
        if needs_transcode:
            raise OSError(
                f"image format {mime_type} is not natively supported and Pillow is unavailable to transcode"
            ) from None
        logger.warning(
            "max_image_edge=%s requested but Pillow is not installed; sending %s at its "
            "original size. Install power-loop[images] (or Pillow) to enforce the limit.",
            max_edge, path.name,
        )
        return _file_to_data_url(path, mime_type)
    try:
        with Image.open(path) as opened:
            try:
                orientation = opened.getexif().get(274, 1)
            except Exception:
                orientation = 1
            img = ImageOps.exif_transpose(opened)
            within_edge = not max_edge or max_edge <= 0 or max(img.width, img.height) <= max_edge
            if not needs_transcode and within_edge and orientation in (None, 1):
                return _file_to_data_url(path, mime_type)  # already within budget & upright
            if max_edge and max_edge > 0 and max(img.width, img.height) > max_edge:
                scale = max_edge / float(max(img.width, img.height))
                img = img.resize(
                    (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
                )
            has_alpha = (
                img.mode in ("RGBA", "LA")
                or (img.mode == "P" and "transparency" in img.info)
            )
            if has_alpha:
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                out_img = bg
            else:
                out_img = img.convert("RGB")
            buf = io.BytesIO()
            out_img.save(buf, format="JPEG", quality=85, optimize=True)
        payload = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{payload}"
    except OSError:
        # 文件读不到不是「缩放失败」——报 "sending it at original size" 会把调用方引到
        # 图像解码上，而真正的毛病在路径。交给上层按「读不到」降级。
        raise
    except Exception as exc:  # noqa: BLE001 — non-native decode failures must degrade, not 400
        if needs_transcode:
            raise OSError(f"cannot transcode non-native image {mime_type}: {exc}") from exc
        logger.warning("could not downscale %s; sending it at original size", path.name,
                       exc_info=True)
        return _file_to_data_url(path, mime_type)


def _render_image_attachment(ref: AttachmentRef, path: Path, capabilities: ModelCapabilities) -> PreparedAttachment:
    """图片 → 原生 image 块；模型没声明看图能力时 → **明确的**文本占位。

    为什么不抛：一次 render 同时渲染**历史**和本轮输入。一个定义换到看不了图的模型之后，
    历史里的图会让整个 send 抛异常、会话彻底不可用——而历史是既成事实，不是调用方的错。

    为什么降级不等于回到老毛病：老实现塞的是一句含糊的
    "The current model does not support image input"，混在附件描述里，模型读过去照样按
    「我看过这张图」的语气编答案。这里的占位必须做到两件事——**说清楚模型没有看到**，并且
    **给出把图找回来的坐标**（``ref``，由宿主解释和回取原件）。
    调用方想要「发图给看不了图的模型就报错」，用 ``capabilities.require_image_input()`` 自查。
    """
    if capabilities.supports_image_input is True:
        try:
            url = _downscale_to_data_url(path, ref.mime_type, capabilities.max_image_edge)
        except OSError as exc:
            # 文件读不到（路径解析错、被清理、权限）——**降级，不抛**。抛出去的代价与
            # 能力不匹配那一路完全一样：一次 render 同时渲染历史与本轮，一个读不到的
            # 附件会让每一次 send 都失败，重试耗尽后整个 run 终止。例如在容器环境中
            # 刚生成的图因相对路径按进程 cwd 解析而找不到，agent 就此停在半路。
            logger.warning("image %s could not be read (%s); surfaced as a text placeholder",
                           ref.filename, exc)
            text = (
                f"[图片 {describe_attachment_ref(ref)}——**这个文件读不到，你没有看到它的内容**。"
                "不要凭空描述这张图；需要看就按上面的坐标用视觉工具重新取它。]"
            )
            return PreparedAttachment(
                ref=ref,
                text_fallback=text,
                rendered_parts=({"type": "text", "text": text},),
                strategy="image-unreadable",
            )
        part = {"type": "image_url", "image_url": {"url": url}}
        return PreparedAttachment(ref=ref, rendered_parts=(part,), strategy="native-image")

    logger.warning(
        "image %s not sent: model %r has not declared image support (supports_image_input=%r); "
        "surfaced as a text placeholder instead",
        ref.filename, capabilities.model or "<unnamed>", capabilities.supports_image_input,
    )
    text = (
        f"[图片 {describe_attachment_ref(ref)}——**当前模型看不了图片，你没有看到它的内容**。"
        "不要凭空描述这张图；需要时由可看图的工具或模型按上面的坐标回取原图。]"
    )
    return PreparedAttachment(
        ref=ref,
        text_fallback=text,
        rendered_parts=({"type": "text", "text": text},),
        strategy="image-unsupported",
    )


def describe_attachment_ref(ref: AttachmentRef) -> str:
    """``shot.png · file_uuid=491b…`` —— 蒸馏与降级共用的一行标识。"""
    return f"{ref.filename} · {ref.ref}" if ref.ref else ref.filename


def _render_pdf_attachment(ref: AttachmentRef, path: Path, capabilities: ModelCapabilities) -> PreparedAttachment:
    """PDFs are always delivered as EXTRACTED TEXT.

    Native PDF transmission is not implemented by this library on any transport, so a
    ``supports_pdf_input_*`` capability field would be a promise nothing keeps — it was
    removed rather than left as decoration. Text extraction is a faithful path for a text
    PDF (the content really does reach the model), so it is not a silent downgrade and does
    not raise.

    A PDF no text can be extracted from (a scan, an image-only export, an encrypted file, a
    file that is gone) degrades to an explicit placeholder — it used to RAISE, and a render
    covers history as well as the new input, so one scanned PDF a user sent made EVERY later
    send of that session fail (retries exhausted → run degraded). The placeholder is not the
    vague "[Attached PDF] no readable text" that invites an unfounded answer: it says plainly
    the model did NOT read it and why, and carries the host's recall coordinate.
    """
    extracted_text = _extract_pdf_text(path)
    if not extracted_text:
        if not path.is_file():
            why = "这个文件读不到"
        elif PdfReader is None:
            why = "运行环境没有 PDF 解析库，读不出文字"
        else:
            why = "提取不到文字（扫描件、纯图片导出或加密的 PDF）"
        logger.warning("PDF %s: %s; surfaced as a text placeholder", ref.filename, why)
        text = (
            f"[PDF {describe_attachment_ref(ref)}——{why}，**你没有读到它的内容**。"
            "不要凭空描述或猜测里面写了什么；需要的话请对方给文字版，"
            "或把页面转成图片后用能看图的方式去看。]"
        )
        return PreparedAttachment(
            ref=ref,
            text_fallback=text,
            rendered_parts=({"type": "text", "text": text},),
            strategy="pdf-unreadable",
        )
    text = f"[Attached PDF: {ref.filename}]\n\n{extracted_text}"
    return PreparedAttachment(
        ref=ref,
        text_fallback=text,
        rendered_parts=({"type": "text", "text": text},),
        strategy="pdf-extracted-text",
    )


def prepare_attachment(ref_payload: dict[str, Any], capabilities: ModelCapabilities) -> PreparedAttachment:
    ref = AttachmentRef(
        path=str(ref_payload.get("path") or ""),
        filename=str(ref_payload.get("filename") or Path(str(ref_payload.get("path") or "attachment")).name),
        mime_type=str(ref_payload.get("mime_type") or "application/octet-stream"),
        kind=str(ref_payload.get("kind") or "other"),
        ref=str(ref_payload.get("ref") or ""),
    )
    path = Path(ref.path)

    if ref.kind == "image":
        return _render_image_attachment(ref, path, capabilities)
    if ref.kind == "pdf":
        return _render_pdf_attachment(ref, path, capabilities)

    # 认不出的类型：降级成**明说没读到**的占位，不抛。
    #
    # 原先这里抛 ModelCapabilityError，理由是「占位符读起来像文件已经被读过」——那个理由
    # 对含糊的占位成立，对下面这句不成立：它明确写着模型没有拿到内容，并给出回取坐标。
    # 而抛出去的代价是整个会话不可用：一次 render 同时渲染历史与本轮，历史里躺着一个认不出
    # 类型的附件，之后**每一次** send 都失败。例如某些精简容器镜像里
    # `.webp` 猜不出 MIME（见 _EXT_MIME_FALLBACK），agent 处理完配图正要看一眼，会话就死了。
    logger.warning("attachment %s has unsupported type %r; surfaced as a text placeholder",
                   ref.filename, ref.mime_type)
    text = (
        f"[附件 {describe_attachment_ref(ref)}（类型 {ref.mime_type}）——**这个类型发不进上下文，"
        "你没有读到它的内容**。不要凭空描述它；需要的话先把它转成图片或可提取文本的 PDF。]"
    )
    return PreparedAttachment(
        ref=ref,
        text_fallback=text,
        rendered_parts=({"type": "text", "text": text},),
        strategy="unsupported-type",
    )


_RAW_IMAGE_BLOCK_TYPES = frozenset({"image_url", "image", "input_image"})
_RAW_IMAGE_PLACEHOLDER = (
    "[图片——**当前模型看不了图片，你没有看到它的内容**。不要凭空描述这张图；"
    "需要知道图里有什么，就用能看图的工具，或请对方用文字说明。]"
)


def render_message_content(content: Any, role: str, capabilities: ModelCapabilities) -> Any:
    if not isinstance(content, list) or role != "user":
        return content

    rendered: list[dict[str, Any]] = []
    debug_strategies: list[str] = []
    for block in content:
        if isinstance(block, str):
            rendered.append({"type": "text", "text": block})
            continue
        if not isinstance(block, dict):
            rendered.append({"type": "text", "text": str(block)})
            continue

        block_type = block.get("type")
        if block_type == "text":
            text = str(block.get("text") or "")
            if text:
                rendered.append({"type": "text", "text": text})
            continue

        if block_type == "attachment":
            prepared = prepare_attachment(block.get("attachment") or {}, capabilities)
            debug_strategies.append(prepared.strategy)
            rendered.extend(prepared.rendered_parts)
            continue

        if block_type in _RAW_IMAGE_BLOCK_TYPES and not capabilities.sees_images:
            # A host (or a follow-up that carried user blocks through) may hand over a ready-made
            # image block instead of an ``attachment``. It gets the same capability gate: sent
            # as-is, a model that cannot see either 400s the whole request or quietly ignores the
            # picture and answers as if it had looked.
            logger.warning(
                "raw %s block not sent: model %r has not declared image support; "
                "surfaced as a text placeholder instead",
                block_type, capabilities.model or "<unnamed>",
            )
            debug_strategies.append("image-unsupported")
            rendered.append({"type": "text", "text": _RAW_IMAGE_PLACEHOLDER})
            continue

        rendered.append(block)

    text_parts = [part.get("text", "") for part in rendered if isinstance(part, dict) and part.get("type") == "text"]
    non_text_parts = [part for part in rendered if not (isinstance(part, dict) and part.get("type") == "text")]

    if not non_text_parts:
        return "\n\n".join(text for text in text_parts if text).strip()

    if text_parts:
        merged: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join(text for text in text_parts if text).strip()}]
        merged.extend(non_text_parts)
        return [part for part in merged if not (part.get("type") == "text" and not part.get("text"))]

    return non_text_parts