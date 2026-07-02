import asyncio
import json
import random
import time
import traceback
from pathlib import Path

import httpx
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star
from astrbot.api import logger
from astrbot.api import AstrBotConfig
import astrbot.api.message_components as Comp
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

from .utils.captioner import caption_image
from .utils.pr import PhoebeHubPR
from .utils.preprocess import process as preprocess_image, unique_name
from .utils.helpers import (
    MEMES_URL,
    BASE_URL,
    PLUGIN_NAME,
    load_synonyms,
    collect_staging_names,
    clean_expired_cache,
    fuzzy_match,
)


class PhoebeHubPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig = None):
        super().__init__(context)
        config = config or {}

        self.cache_ttl = int(config.get("cache_ttl", 300))
        self.trigger_keywords = config.get("trigger_keywords", ["啾比"])
        self.proxy = config.get("proxy", "") or None
        self.cache_max_hours = int(config.get("cache_max_hours", 24))
        self.vision_provider_id = config.get("vision_provider_id", "") or ""
        self.github_token = config.get("github_token", "") or ""
        self.github_target_owner = config.get("github_target_owner", "") or ""
        self.upload_auth = config.get("upload_auth", "admin") or "admin"
        self.search_algorithm = config.get("search_algorithm", "v1") or "v1"

        self.image_dir = (
            Path(get_astrbot_data_path()) / "plugin_data" / PLUGIN_NAME / "images"
        )
        self.image_dir.mkdir(parents=True, exist_ok=True)

        self.staging_dir = (
            Path(get_astrbot_data_path()) / "plugin_data" / PLUGIN_NAME / "staging"
        )
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        cleaned = clean_expired_cache(self.image_dir, self.cache_max_hours)
        if cleaned:
            logger.info(f"[phoebehub] 启动时清理了 {cleaned} 个过期缓存文件")

        self._cache_data = None
        self._cache_time = 0.0
        self._synonyms = load_synonyms(Path(__file__).parent)

    # ------------------------------------------------------------------
    # Message / command handlers
    # ------------------------------------------------------------------

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_message(self, event: AstrMessageEvent):
        raw_text = event.message_str.strip()
        if raw_text not in self.trigger_keywords:
            return

        t_start = time.time()
        try:
            meme, local_path = await self._pick_random_meme_verified(max_attempts=5)
            if meme is None:
                yield event.plain_result("暂时没有表情包哦~菲比还在收集中！")
                event.stop_event()
                return
            if local_path is None:
                yield event.plain_result("图片下载失败了~ 稍后再试试吧。")
                event.stop_event()
                return

            title = meme.get("title", "菲比")
            yield event.chain_result(
                [
                    Comp.Plain(f"{title}\n"),
                    Comp.Image.fromFileSystem(str(local_path)),
                ]
            )

            logger.info(
                f"[phoebehub] 完成: {title} ({local_path.name}), "
                f"总耗时={time.time() - t_start:.1f}s"
            )
            event.stop_event()

        except httpx.HTTPError as e:
            logger.error(f"[phoebehub] 网络请求异常: {e}")
            yield event.plain_result("获取表情包失败，网络好像出了点问题~")
            event.stop_event()
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"[phoebehub] 数据解析异常: {e}")
            yield event.plain_result("表情包数据解析失败，请稍后再试~")
            event.stop_event()
        except Exception as e:
            logger.error(f"[phoebehub] 未知错误: {e}")
            yield event.plain_result("呜哇，出错了~ 请稍后再试。")
            event.stop_event()

    @filter.command("搜比")
    async def search_meme(self, event: AstrMessageEvent):
        parts = event.message_str.strip().split(maxsplit=2)
        keyword = parts[1] if len(parts) > 1 else ""
        if not keyword:
            yield event.plain_result("请提供搜索关键词，例如：/搜比 好馋 5")
            event.stop_event()
            return

        limit = 3
        if len(parts) > 2:
            try:
                limit = max(1, min(int(parts[2]), 10))
            except ValueError:
                pass

        try:
            memes = await self._load_memes()
            if not memes:
                yield event.plain_result("暂时没有表情包哦~菲比还在收集中！")
                event.stop_event()
                return

            kw = keyword.strip()
            results = fuzzy_match(kw, memes, limit, self.search_algorithm, self._synonyms)

            if results:
                best_score = results[0][1]
                header = (
                    "找到以下表情包："
                    if best_score == 1.0
                    else "未找到完全匹配的表情包，以下为相似结果："
                )
                lines = [header]
                chain = []
                for i, (title, score, meme) in enumerate(results, 1):
                    lines.append(f"{i}. {title}（匹配度 {score:.0%}）")
                msg = "\n".join(lines)
                chain.append(Comp.Plain(msg + "\n"))
                for _, _, meme in results:
                    path = await self._ensure_local_image(meme["url"], meme)
                    if path:
                        chain.append(Comp.Image.fromFileSystem(str(path)))
                yield event.chain_result(chain)
            else:
                yield event.plain_result(
                    f"没有找到与「{kw}」相关的表情包，请换个搜索词试试~"
                )

            event.stop_event()

        except Exception as e:
            logger.error(f"[phoebehub] 搜索异常: {e}")
            yield event.plain_result("搜索出错了，请稍后再试~")
            event.stop_event()

    def _check_auth(self, event: AstrMessageEvent) -> bool:
        """Return True if upload_auth allows this sender."""
        if self.upload_auth == "everyone":
            return True
        return event.is_admin()

    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    @filter.command("传比")
    async def upload_meme(self, event: AstrMessageEvent):
        if not self._check_auth(event):
            yield event.plain_result("只有 bot 管理员才能上传图片～")
            event.stop_event()
            return
        parts = event.message_str.strip().split(maxsplit=1)
        name = parts[1].strip() if len(parts) > 1 else ""
        safe = ""
        if name:
            safe = "".join(c for c in name if c.isalnum() or c in "_-. " or "\u4e00" <= c <= "\u9fff")
            safe = safe.strip().strip(".")

        if not safe and not self.vision_provider_id:
            yield event.plain_result(
                "请提供表情包名字，例如：/传比 开心菲比\n"
                "（或在配置里设置 vision_provider_id 以启用 AI 自动命名）"
            )
            event.stop_event()
            return
        if name and not safe:
            yield event.plain_result("名字里至少要有一个有效字符哦~")
            event.stop_event()
            return

        images = [c for c in event.message_obj.message if isinstance(c, Comp.Image)]

        if not images:
            for comp in event.message_obj.message:
                if isinstance(comp, Comp.Reply) and comp.chain:
                    images = [c for c in comp.chain if isinstance(c, Comp.Image)]
                    if images:
                        break

        if not images:
            yield event.plain_result("没找到图片，请把图片和 /传比 一起发出来，或回复一条带图片的消息~")
            event.stop_event()
            return

        uploader = f"{event.get_platform_name() or 'unknown'}:{event.get_sender_id()}"

        results = []
        for idx, img in enumerate(images):
            try:
                src_path = await img.convert_to_file_path()
            except Exception as e:
                logger.warning(f"[phoebehub] 图片下载失败: {e}")
                results.append(("fail", f"下载失败: {e}"))
                continue

            ai_name = ""
            ai_description = ""
            user_hint_for_model = safe if safe else ""
            if len(images) > 1 and safe:
                user_hint_for_model = f"{safe}{idx + 1}"

            if self.vision_provider_id:
                cap = await caption_image(
                    self.context,
                    self.vision_provider_id,
                    src_path,
                    user_hint=user_hint_for_model,
                )
                if cap:
                    ai_name = cap.name
                    ai_description = cap.description

            if safe:
                stem = safe
            elif ai_name:
                stem = ai_name
            else:
                stem = f"未命名{idx + 1}"
            try:
                tmp_stem = f"._tmp_{idx}_{random.randrange(10**6)}_{stem}"
                proc = preprocess_image(Path(src_path), self.staging_dir, name_stem=tmp_stem)
            except Exception as e:
                logger.error(f"[phoebehub] 预处理失败: {e}")
                results.append(("fail", f"{stem}: 预处理失败"))
                continue

            ext = proc.fmt
            taken = collect_staging_names(self.staging_dir, self._cache_data)
            logger.warning(f"[phoebehub] taken={taken} stem={stem} ext={ext}")
            final_name = unique_name(taken, stem, ext)
            logger.warning(f"[phoebehub] unique_name → {final_name}")
            taken.add(final_name)

            final_path = self.staging_dir / final_name
            if proc.path != final_path:
                proc.path.rename(final_path)

            sidecar = {
                "name": stem,
                "filename": final_name,
                "fmt": ext,
                "original_bytes": proc.original_bytes,
                "final_bytes": proc.final_bytes,
                "width": proc.width,
                "height": proc.height,
                "uploaded_by": uploader,
                "uploaded_at": int(time.time()),
                "source_filename": Path(src_path).name,
                "note": proc.note,
                "ai_description": ai_description,
                "user_hint": safe,
            }
            (self.staging_dir / f"{final_name}.json").write_text(
                json.dumps(sidecar, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            desc_snippet = f"  「{ai_description}」" if ai_description else ""
            results.append((
                "ok",
                f"{final_name}  {proc.original_bytes // 1024}KB→{proc.final_bytes // 1024}KB  {proc.width}x{proc.height}{desc_snippet}",
            ))
            logger.info(
                f"[phoebehub] staged: {final_name} "
                f"({proc.original_bytes} → {proc.final_bytes} bytes) by {uploader}"
            )

        lines = []
        for status, text in results:
            mark = "✓" if status == "ok" else "✗"
            lines.append(f"{mark} {text}")
        ok_count = sum(1 for s, _ in results if s == "ok")
        header = (
            f"已暂存 {ok_count}/{len(results)} 张，待 /pr提交 时打包发送。"
            if ok_count
            else "全部失败"
        )
        yield event.plain_result("\n".join([header, *lines]))
        event.stop_event()

    @filter.command("啾比帮助")
    async def help_cmd(self, event: AstrMessageEvent):
        yield event.chain_result([
            Comp.Plain(
                "菲比表情包插件使用说明\n"
                "━━━━━━━━━━━━━━━━\n"
                "啾比            随机发一张表情包\n"
                "/搜比 <关键词> [数量]  搜索表情包\n"
                "/传比 [名字(可选)]     上传图片到暂存区\n"
                "/传比列表        查看暂存区中的图片\n"
                "/改比 <序号>    修改名字/描述\n"
                "例: /改比 1 名字=暴爽菲比 描述=开心\n"
                "/删比 <序号>     从暂存区删除图片\n"
                "/pr提交         提交暂存区所有图片到 GitHub PR\n"
                "/pr状态         查看已提交 PR 的合并/关闭状态"
            ),
        ])
        event.stop_event()

    @filter.command("传比列表")
    async def list_staging(self, event: AstrMessageEvent):
        images = sorted(
            f for f in self.staging_dir.iterdir()
            if f.is_file() and f.suffix in (".webp", ".gif", ".jpg", ".jpeg", ".png")
        )
        if not images:
            yield event.plain_result("staging 目录为空，没有待提交的图片～")
            event.stop_event()
            return

        lines = ["当前 staging 中的图片："]
        for idx, img in enumerate(images, 1):
            sidecar_path = self.staging_dir / f"{img.name}.json"
            desc = ""
            if sidecar_path.exists():
                try:
                    data = json.loads(sidecar_path.read_text(encoding="utf-8"))
                    desc = data.get("ai_description", "")
                except Exception:
                    pass
            desc_snippet = f"  「{desc}」" if desc else ""
            lines.append(f"#{idx}  {img.name}{desc_snippet}")
        lines.append("")
        lines.append("使用 /改比 <序号> [名字=xxx] [描述=xxx] 修改")
        yield event.plain_result("\n".join(lines))
        event.stop_event()

    @filter.command("改比")
    async def edit_staging(self, event: AstrMessageEvent):
        if not self._check_auth(event):
            yield event.plain_result("只有 bot 管理员才能修改～")
            event.stop_event()
            return
        parts = event.message_str.strip().split(maxsplit=2)
        if len(parts) < 2:
            yield event.plain_result("用法：/改比 <序号> [名字=xxx] [描述=xxx]")
            event.stop_event()
            return

        try:
            idx = int(parts[1]) - 1
        except ValueError:
            yield event.plain_result("序号必须是数字")
            event.stop_event()
            return

        images = sorted(
            f for f in self.staging_dir.iterdir()
            if f.is_file() and f.suffix in (".webp", ".gif", ".jpg", ".jpeg", ".png")
        )
        if idx < 0 or idx >= len(images):
            yield event.plain_result(f"序号超出范围，当前共 {len(images)} 张图片")
            event.stop_event()
            return

        img = images[idx]
        sidecar_path = self.staging_dir / f"{img.name}.json"
        if not sidecar_path.exists():
            yield event.plain_result(f"找不到 {img.name} 的元数据文件")
            event.stop_event()
            return

        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except Exception as e:
            yield event.plain_result(f"读取元数据失败: {e}")
            event.stop_event()
            return

        old_name = sidecar.get("name", "")
        fmt = sidecar.get("fmt", img.suffix.lstrip("."))

        if len(parts) < 3:
            desc = sidecar.get("ai_description", "")
            info = [f"当前 #{parts[1]}：", f"  文件：{img.name}", f"  名字：{old_name}"]
            if desc:
                info.append(f"  描述：{desc}")
            yield event.plain_result("\n".join(info))
            event.stop_event()
            return

        new_name = None
        new_desc = None
        for pair in parts[2].split():
            if "=" not in pair:
                continue
            key, val = pair.split("=", 1)
            val = val.strip()
            if key == "名字" and val:
                new_name = val
            elif key == "描述" and val:
                new_desc = val

        if new_name is None and new_desc is None:
            yield event.plain_result("未识别到有效的修改项，格式：名字=xxx 描述=xxx")
            event.stop_event()
            return

        changes = []

        if new_name is not None:
            new_filename = f"{new_name}.{fmt}"
            existing = {
                f.name for f in self.staging_dir.iterdir()
                if f.is_file() and f.name != img.name and f.suffix != ".json"
            }
            if new_filename in existing:
                yield event.plain_result(f"名字「{new_name}」已在 staging 中，请换一个")
                event.stop_event()
                return

            old_filename = img.name
            new_img_path = self.staging_dir / new_filename
            new_sidecar_path = self.staging_dir / f"{new_filename}.json"

            img.rename(new_img_path)
            sidecar_path.rename(new_sidecar_path)

            sidecar["name"] = new_name

            changes.append(f"名字: {old_name} → {new_name}")
            changes.append(f"文件: {old_filename} → {new_filename}")

            img = new_img_path
            sidecar_path = new_sidecar_path

        if new_desc is not None:
            old_desc = sidecar.get("ai_description", "")
            sidecar["ai_description"] = new_desc
            changes.append(f"描述: {old_desc or '空'} → {new_desc}")

        sidecar_path.write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        yield event.plain_result("修改完成：\n" + "\n".join(changes))
        event.stop_event()

    @filter.command("删比")
    async def delete_staging(self, event: AstrMessageEvent):
        if not self._check_auth(event):
            yield event.plain_result("只有 bot 管理员才能删除～")
            event.stop_event()
            return
        parts = event.message_str.strip().split(maxsplit=1)
        if len(parts) < 2:
            yield event.plain_result("用法：/删比 <序号>")
            event.stop_event()
            return
        try:
            idx = int(parts[1]) - 1
        except ValueError:
            yield event.plain_result("序号必须是数字")
            event.stop_event()
            return

        images = sorted(
            f for f in self.staging_dir.iterdir()
            if f.is_file() and f.suffix in (".webp", ".gif", ".jpg", ".jpeg", ".png")
        )
        if idx < 0 or idx >= len(images):
            yield event.plain_result(f"序号超出范围，当前共 {len(images)} 张图片")
            event.stop_event()
            return

        img = images[idx]
        sidecar_path = self.staging_dir / f"{img.name}.json"

        img.unlink()
        if sidecar_path.exists():
            sidecar_path.unlink()

        yield event.plain_result(f"已删除 {img.name} 及其元数据")
        event.stop_event()

    @filter.command("pr提交", alias=["提交pr"])
    async def pr_submit(self, event: AstrMessageEvent):
        if not self._check_auth(event):
            yield event.plain_result("只有 bot 管理员才能提交 PR～")
            event.stop_event()
            return
        if not self.github_token:
            yield event.plain_result("请先在插件配置中设置 github_token 才能自动提交 PR～")
            event.stop_event()
            return

        staged = [f for f in self.staging_dir.iterdir() if f.is_file()]
        images = [f for f in staged if f.suffix in (".webp", ".gif", ".jpg", ".jpeg", ".png")]
        if not images:
            yield event.plain_result("staging 目录为空，请先用 /传比 上传图片～")
            event.stop_event()
            return

        yield event.plain_result(f"正在提交 {len(images)} 张图片到 GitHub，请稍候…")

        fork_owner = self.github_target_owner or None
        try:
            pr_client = PhoebeHubPR(
                self.github_token,
                proxy=self.proxy,
            )

            result = await pr_client.submit_pr(self.staging_dir, fork_owner=fork_owner)

        except Exception as e:
            resp_body = getattr(e, "response", None)
            if resp_body is not None:
                resp_body = resp_body.text[:2000]
            logger.error(f"[phoebehub] PR 提交失败: {e}\n{traceback.format_exc()}\n响应体: {resp_body}")
            yield event.plain_result(f"提交失败: {e}")
            event.stop_event()
            return

        if result["ok"]:
            lines = [
                f"✓ 已提交 {len(images)} 张图片",
            ]
            branch_info = result.get("branch")
            if branch_info:
                lines.append(f"  分支: {branch_info}")
            if result.get("pr_url"):
                lines.append(f"  PR: {result['pr_url']}")

            yield event.plain_result("\n".join(lines))

            for f in staged:
                f.unlink()
            logger.info("[phoebehub] staging 已清理")
        else:
            yield event.plain_result(f"提交失败: {result['message']}")

        event.stop_event()

    @filter.command("pr状态")
    async def pr_status(self, event: AstrMessageEvent):
        if not self.github_token:
            yield event.plain_result("请先在插件配置中设置 github_token～")
            event.stop_event()
            return

        try:
            pr_client = PhoebeHubPR(
                self.github_token,
                proxy=self.proxy,
            )
            user = await pr_client.get_user()
            fork_owner = user["login"]
            prs = await pr_client.list_prs_from_fork(fork_owner, state="all")
        except Exception as e:
            logger.error(f"[phoebehub] PR 状态查询失败: {e}")
            yield event.plain_result(f"查询失败: {e}")
            event.stop_event()
            return

        if not prs:
            yield event.plain_result("暂无 PR 记录～")
            event.stop_event()
            return

        lines = [f"PR 状态 (共 {len(prs)} 个)："]
        for pr in prs:
            num = pr.get("number", "?")
            title = pr.get("title", "?")
            state = pr.get("state", "?")
            merged_at = pr.get("merged_at")
            html_url = pr.get("html_url", "?")

            if state == "open":
                badge = "⏳ 开放中"
            elif merged_at:
                badge = "✅ 已合并"
            else:
                badge = "❌ 已关闭（未合并）"

            lines.append(f"\n#{num} {badge}")
            lines.append(f"   {title}")
            lines.append(f"   {html_url}")

        yield event.chain_result([
            Comp.Plain("\n".join(lines)),
        ])
        event.stop_event()

    # ------------------------------------------------------------------
    # LLM Tool: random meme
    # ------------------------------------------------------------------

    @filter.llm_tool(name="send_random_meme")
    async def llm_random_meme(self, event: AstrMessageEvent):
        '''发送一张随机菲比(Phoebe)表情包。获取随机菲比表情包的标题、描述和图片地址供你使用。
        '''
        meme, local_path = await self._pick_random_meme_verified(max_attempts=5)
        if meme is None:
            yield event.plain_result("暂时没有表情包哦~菲比还在收集中！")
            return
        if local_path is None:
            yield event.plain_result("图片下载失败了~ 稍后再试试吧。")
            return

        title = meme.get("title", "菲比")
        desc = meme.get("description", "")
        url = meme.get("url", "")
        full_url = f"{BASE_URL}/{url}"

        info = f"表情包标题: {title}"
        if desc:
            info += f"\n描述: {desc}"
        info += f"\n图片地址: {full_url}"
        info += f"\n本地路径: {local_path}"

        yield event.plain_result(info)

    # ------------------------------------------------------------------
    # LLM Tool: search meme
    # ------------------------------------------------------------------

    @filter.llm_tool(name="search_meme")
    async def llm_search_meme(self, event: AstrMessageEvent, keyword: str, limit: int = 3):
        '''搜索菲比(Phoebe/phoebehub)表情包。当用户提到菲比表情包或需要查找菲比表情包时使用，返回匹配的表情包标题、图片地址和本地路径供你使用。

        Args:
            keyword(string): 搜索关键词，如"开心"、"好馋"、"无语"等描述菲比表情包内容的词语
            limit(number): 返回结果数量上限，默认3，最大10
        '''
        memes = await self._load_memes()
        if not memes:
            yield event.plain_result("暂时没有表情包哦~菲比还在收集中！")
            return

        actual_limit = max(1, min(int(limit), 10))
        results = fuzzy_match(keyword, memes, actual_limit, self.search_algorithm, self._synonyms)

        if not results:
            yield event.plain_result(f"没有找到与「{keyword}」相关的表情包")
            return

        lines = [f"找到 {len(results)} 个相关表情包："]
        for title, score, meme in results:
            desc = meme.get("description", "")
            url = meme.get("url", "")
            full_url = f"{BASE_URL}/{url}"
            path = await self._ensure_local_image(meme["url"], meme)
            lines.append(f"\n· {title}（匹配度 {score:.0%}）")
            if desc:
                lines.append(f"  描述: {desc}")
            lines.append(f"  图片地址: {full_url}")
            if path:
                lines.append(f"  本地路径: {path}")

        yield event.plain_result("\n".join(lines))

    # ------------------------------------------------------------------
    # Stateful helpers (need instance config / cache)
    # ------------------------------------------------------------------

    def _client(self) -> httpx.AsyncClient:
        kwargs: dict = {"timeout": 120}
        if self.proxy:
            kwargs["proxy"] = self.proxy
        return httpx.AsyncClient(**kwargs)

    async def _load_memes(self) -> list:
        now = time.time()
        if self._cache_data is None or now - self._cache_time > self.cache_ttl:
            t0 = time.time()
            async with self._client() as client:
                resp = await client.get(MEMES_URL, timeout=15)
                resp.raise_for_status()
                self._cache_data = resp.json()
            memes = self._cache_data.get("memes", [])
            logger.info(
                f"[phoebehub] memes.json 加载完成: "
                f"{len(memes)} 个, "
                f"耗时={time.time() - t0:.1f}s"
            )
            self._cache_time = now
        return self._cache_data.get("memes", [])

    async def _get_random_meme(self) -> dict | None:
        memes = await self._load_memes()
        return random.choice(memes) if memes else None

    async def _pick_random_meme_verified(self, max_attempts: int = 3) -> tuple[dict | None, Path | None]:
        memes = await self._load_memes()
        if not memes:
            return None, None
        indices = list(range(len(memes)))
        random.shuffle(indices)
        for i in indices[:max_attempts]:
            meme = memes[i]
            path = await self._ensure_local_image(meme["url"], meme)
            if path:
                return meme, path
        # last resort: try the cached one even if download fails
        idx = indices[0]
        meme = memes[idx]
        local_path = self.image_dir / f"{meme['id']}{Path(meme['url']).suffix}"
        if local_path.exists():
            return meme, local_path
        return meme, None

    async def _ensure_local_image(self, url_path: str, meme: dict) -> Path | None:
        local_path = self.image_dir / f"{meme['id']}{Path(url_path).suffix}"
        if local_path.exists():
            return local_path

        max_retries = 3
        for attempt in range(max_retries):
            t0 = time.time()
            try:
                async with self._client() as client:
                    resp = await client.get(f"{BASE_URL}/{url_path}")
                    resp.raise_for_status()
                    local_path.write_bytes(resp.content)
                logger.info(
                    f"[phoebehub] 图片下载完成: {local_path.name}, "
                    f"{len(resp.content)} bytes, "
                    f"耗时={time.time() - t0:.1f}s"
                )
                return local_path
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = 2**attempt
                    logger.warning(
                        f"[phoebehub] 图片下载失败(第{attempt + 1}/{max_retries}次): {e}, "
                        f"{wait}s后重试..."
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error(
                        f"[phoebehub] 图片下载失败(已重试{max_retries}次): {e}"
                    )

        if local_path.exists():
            logger.warning(f"[phoebehub] 使用本地缓存保底: {local_path.name}")
            return local_path

        return None

    async def terminate(self):
        pass
