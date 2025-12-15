# projz_renpy_translation, a translator for RenPy games
# Copyright (C) 2023  github.com/abse4411
# Modified by LouisLau-art to add Doubao-Seed-Translation support
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import asyncio
import logging
import time
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor

import httpx

from trans import Translator
from translation_provider.base import Provider, register_provider
from util import strip_or_none
from util.renpy import strip_tags

# Doubao Seed Translation 支持的语言映射
# 将项目中使用的语言名映射到 Doubao 的语言编码
LANGUAGE_MAP = {
    # 中文
    'Chinese': 'zh',
    'chinese': 'zh',
    '中文': 'zh',
    '简体中文': 'zh',
    'Chinese (simplified)': 'zh',
    # 繁体中文
    'Chinese (traditional)': 'zh-Hant',
    '繁體中文': 'zh-Hant',
    'Traditional Chinese': 'zh-Hant',
    # 英语
    'English': 'en',
    'english': 'en',
    '英语': 'en',
    # 日语
    'Japanese': 'ja',
    'japanese': 'ja',
    '日语': 'ja',
    # 韩语
    'Korean': 'ko',
    'korean': 'ko',
    '韩语': 'ko',
    # 德语
    'German': 'de',
    'german': 'de',
    '德语': 'de',
    # 法语
    'French': 'fr',
    'french': 'fr',
    '法语': 'fr',
    # 西班牙语
    'Spanish': 'es',
    'spanish': 'es',
    '西班牙语': 'es',
    # 意大利语
    'Italian': 'it',
    'italian': 'it',
    '意大利语': 'it',
    # 葡萄牙语
    'Portuguese': 'pt',
    'portuguese': 'pt',
    '葡萄牙语': 'pt',
    # 俄语
    'Russian': 'ru',
    'russian': 'ru',
    '俄语': 'ru',
    # 泰语
    'Thai': 'th',
    'thai': 'th',
    '泰语': 'th',
    # 越南语
    'Vietnamese': 'vi',
    'vietnamese': 'vi',
    '越南语': 'vi',
    # 阿拉伯语
    'Arabic': 'ar',
    'arabic': 'ar',
    '阿拉伯语': 'ar',
    # 捷克语
    'Czech': 'cs',
    'czech': 'cs',
    # 丹麦语
    'Danish': 'da',
    'danish': 'da',
    # 芬兰语
    'Finnish': 'fi',
    'finnish': 'fi',
    # 克罗地亚语
    'Croatian': 'hr',
    'croatian': 'hr',
    # 匈牙利语
    'Hungarian': 'hu',
    'hungarian': 'hu',
    # 印尼语
    'Indonesian': 'id',
    'indonesian': 'id',
    # 马来语
    'Malay': 'ms',
    'malay': 'ms',
    # 挪威语
    'Norwegian': 'nb',
    'norwegian': 'nb',
    'Norwegian Bokmål': 'nb',
    # 荷兰语
    'Dutch': 'nl',
    'dutch': 'nl',
    # 波兰语
    'Polish': 'pl',
    'polish': 'pl',
    # 罗马尼亚语
    'Romanian': 'ro',
    'romanian': 'ro',
    # 瑞典语
    'Swedish': 'sv',
    'swedish': 'sv',
    # 土耳其语
    'Turkish': 'tr',
    'turkish': 'tr',
    # 乌克兰语
    'Ukrainian': 'uk',
    'ukrainian': 'uk',
    # Auto (让模型自动检测源语言)
    'Auto': None,
    'auto': None,
}

# 支持的目标语言列表（用于 UI 显示）
SUPPORTED_TARGET_LANGUAGES = [
    'Chinese', 'Chinese (traditional)', 'English', 'Japanese', 'Korean',
    'German', 'French', 'Spanish', 'Italian', 'Portuguese', 'Russian',
    'Thai', 'Vietnamese', 'Arabic', 'Czech', 'Danish', 'Finnish',
    'Croatian', 'Hungarian', 'Indonesian', 'Malay', 'Norwegian',
    'Dutch', 'Polish', 'Romanian', 'Swedish', 'Turkish', 'Ukrainian'
]

SUPPORTED_SOURCE_LANGUAGES = ['Auto'] + SUPPORTED_TARGET_LANGUAGES


class DoubaoSeedTranslator(Translator):
    """
    Doubao-Seed-Translation 翻译器
    使用火山引擎 Ark API 的专用翻译模型
    
    API 限制:
    - 上下文窗口: 4k
    - 最大输入: 1k tokens
    - 最大输出: 3k tokens
    - TPM: 500k
    - RPM: 5k (约 83 req/s)
    """
    
    def __init__(
        self,
        api_key: str,
        target_language: str,
        source_language: str = None,
        model: str = "doubao-seed-translation-250915",
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3/responses",
        max_concurrent: int = 80,
        verbose: bool = True
    ):
        """
        初始化 Doubao Seed 翻译器
        
        Args:
            api_key: 火山引擎 Ark API Key
            target_language: 目标语言 (必填)
            source_language: 源语言 (可选，默认自动检测)
            model: 模型名称
            base_url: API 端点
            max_concurrent: 最大并发数 (默认 80)
            verbose: 是否打印详细信息
        """
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._max_concurrent = max_concurrent
        self._verbose = verbose
        
        # 转换语言编码
        self._target_lang = LANGUAGE_MAP.get(target_language, target_language)
        self._source_lang = LANGUAGE_MAP.get(source_language, source_language) if source_language else None
        
        if self._target_lang is None:
            raise ValueError(f"目标语言 '{target_language}' 必须指定且有效！")
        
        # 统计信息
        self.total_requests = 0
        self.total_tokens = 0
        
        # 创建异步 HTTP 客户端
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            limits=httpx.Limits(max_connections=max_concurrent + 20, max_keepalive_connections=max_concurrent)
        )
        
        # 信号量用于控制并发
        self._semaphore = asyncio.Semaphore(max_concurrent)
        
        # 线程池用于在同步上下文中运行异步代码
        self._executor = ThreadPoolExecutor(max_workers=4)
        
        if self._verbose:
            print(f"[DoubaoSeed] 初始化完成: model={model}, target={self._target_lang}, source={self._source_lang or 'auto'}, max_concurrent={max_concurrent}")

    async def _translate_async(self, text: str) -> str:
        """异步翻译单个文本"""
        async with self._semaphore:
            st_time = time.time()
            
            # 构建请求体
            translation_options = {"target_language": self._target_lang}
            if self._source_lang:
                translation_options["source_language"] = self._source_lang
            
            payload = {
                "model": self._model,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": text,
                                "translation_options": translation_options
                            }
                        ]
                    }
                ]
            }
            
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json"
            }
            
            try:
                response = await self._client.post(
                    self._base_url,
                    json=payload,
                    headers=headers
                )
                response.raise_for_status()
                result = response.json()
                
                # 解析响应
                # 响应格式: {"output": [{"content": [{"text": "translated_text"}]}], "usage": {...}}
                translated_text = result.get("output", [{}])[0].get("content", [{}])[0].get("text", text)
                
                # 更新统计
                self.total_requests += 1
                usage = result.get("usage", {})
                self.total_tokens += usage.get("total_tokens", 0)
                
                if self._verbose:
                    elapsed = time.time() - st_time
                    print(f"[DoubaoSeed {elapsed:.2f}s] {text[:50]}... -> {translated_text[:50]}...")
                
                return translated_text.strip()
                
            except httpx.HTTPStatusError as e:
                logging.error(f"[DoubaoSeed] HTTP 错误: {e.response.status_code} - {e.response.text}")
                return text
            except Exception as e:
                logging.exception(f"[DoubaoSeed] 翻译失败: {e}")
                return text

    async def _translate_batch_async(self, texts: List[str]) -> List[str]:
        """异步批量翻译"""
        tasks = [self._translate_async(text) for text in texts]
        return await asyncio.gather(*tasks)

    def translate(self, text: str) -> str:
        """同步翻译单个文本"""
        stripped_text = strip_or_none(strip_tags(text))
        if stripped_text is None:
            return text
        
        # 在新的事件循环中运行异步代码
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已经在异步上下文中，使用线程池
                import concurrent.futures
                future = self._executor.submit(asyncio.run, self._translate_async(stripped_text))
                return future.result()
            else:
                return loop.run_until_complete(self._translate_async(stripped_text))
        except RuntimeError:
            # 没有事件循环，创建新的
            return asyncio.run(self._translate_async(stripped_text))

    def translate_batch(self, texts: List[str]) -> List[str]:
        """同步批量翻译 (高并发)"""
        # 过滤空文本
        processed_texts = []
        indices = []
        for i, text in enumerate(texts):
            stripped = strip_or_none(strip_tags(text))
            if stripped is not None:
                processed_texts.append(stripped)
                indices.append(i)
        
        if not processed_texts:
            return texts
        
        # 执行批量翻译
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                future = self._executor.submit(asyncio.run, self._translate_batch_async(processed_texts))
                translated = future.result()
            else:
                translated = loop.run_until_complete(self._translate_batch_async(processed_texts))
        except RuntimeError:
            translated = asyncio.run(self._translate_batch_async(processed_texts))
        
        # 重建结果
        result = list(texts)
        for idx, trans in zip(indices, translated):
            result[idx] = trans
        
        return result

    def close(self):
        """关闭客户端"""
        try:
            if self._verbose:
                print(f"[DoubaoSeed] 关闭中... 总请求: {self.total_requests}, 总 tokens: {self.total_tokens}")
            asyncio.run(self._client.aclose())
            self._executor.shutdown(wait=False)
        except Exception as e:
            logging.exception(e)


class DoubaoSeedProvider(Provider):
    """Doubao Seed Translation Provider"""
    
    def __init__(self):
        super().__init__()
        self._api_key = None
        self._load_config()
    
    def _load_config(self):
        """从配置或环境变量加载 API Key"""
        import os
        # 优先从环境变量读取
        self._api_key = os.environ.get('ARK_API_KEY', '')
        
        # 也可以从 config.yaml 的 doubao_seed 部分读取
        try:
            doubao_config = self.config.get('translator', {}).get('doubao_seed', {})
            if not self._api_key and doubao_config.get('api_key'):
                self._api_key = doubao_config.get('api_key')
        except:
            pass
    
    def api_names(self) -> List[str]:
        return ['doubao-seed-translation-250915']
    
    def is_api_editable(self) -> bool:
        return False  # 只有一个模型
    
    def is_source_language_editable(self) -> bool:
        return True
    
    def is_target_language_editable(self) -> bool:
        return True
    
    def default_api(self) -> str:
        return 'doubao-seed-translation-250915'
    
    def default_source_lang(self) -> str:
        return 'Auto'
    
    def default_target_lang(self) -> str:
        return 'Chinese'
    
    def languages_of(self, api: str) -> Tuple[List[str], List[str]]:
        return SUPPORTED_SOURCE_LANGUAGES, SUPPORTED_TARGET_LANGUAGES
    
    def translator_of(self, api: str, source_lang: str, target_lang: str) -> Translator:
        if not self._api_key:
            raise ValueError(
                "未设置 ARK_API_KEY！请通过以下方式之一设置：\n"
                "1. 环境变量: export ARK_API_KEY='your-api-key'\n"
                "2. 在 config.yaml 中添加:\n"
                "   translator:\n"
                "     doubao_seed:\n"
                "       api_key: 'your-api-key'"
            )
        
        return DoubaoSeedTranslator(
            api_key=self._api_key,
            target_language=target_lang,
            source_language=source_lang if source_lang != 'Auto' else None,
            model=api,
            max_concurrent=80,  # 每秒 80 并发
            verbose=True
        )


# 注册 Provider
register_provider('DoubaoSeed', DoubaoSeedProvider())
