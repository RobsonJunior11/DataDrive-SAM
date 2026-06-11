import os
import re
import time
import json
import threading
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
from tkinter import Tk, filedialog
import tkinter as tk
from tkinter import ttk
import urllib.parse

import pandas as pd
import requests
import boto3
from google import genai
from google.genai import types
import google.generativeai as genai_legacy
from tqdm import tqdm
from dotenv import load_dotenv
from unidecode import unidecode

load_dotenv()

# ─── CONFIGURAÇÕES ─────────────────────────────────────────────────────────────
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "")
ML_ACCESS_TOKEN = os.getenv("ML_ACCESS_TOKEN", "")
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

AWS_ACCESS_KEY_ID     = os.getenv("DSP_AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("DSP_AWS_SECRET_ACCESS_KEY", "")
AWS_REGION            = os.getenv("DSP_AWS_REGION", "us-east-1")
S3_BUCKET_NAME        = os.getenv("S3_BUCKET_NAME", "public-csp-bucket")

# Ordem das pastas de imagem no S3
PASTAS_ORDEM = ["BRANCA", "TITLE", "INTEREST", "LUVA"]

VEICULOS_XLSX_PATH = os.getenv(
    "VEICULOS_XLSX_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "veiculos.xlsx"),
)

# ─── Cache ─────────────────────────────────────────────────────────────────────
cache_aplicacao: dict = {}
cache_lock = threading.Lock()


# ══════════════════════════════════════════════════════════════════════════════
#  SERVIÇO S3 — IMAGENS
# ══════════════════════════════════════════════════════════════════════════════

class S3ImageService:
    """Busca URLs de imagens no S3 e as mapeia por PART_NUMBER."""

    def __init__(self, bucket_name: str = S3_BUCKET_NAME,
                 aws_key: str = AWS_ACCESS_KEY_ID,
                 aws_secret: str = AWS_SECRET_ACCESS_KEY,
                 aws_region: str = AWS_REGION):
        self.bucket_name = bucket_name
        self.aws_region  = aws_region
        self._client     = None
        if aws_key and aws_secret:
            try:
                self._client = boto3.client(
                    "s3",
                    region_name=aws_region,
                    aws_access_key_id=aws_key,
                    aws_secret_access_key=aws_secret,
                )
            except Exception as e:
                print(f"[S3] Falha ao criar cliente: {e}")

    def disponivel(self) -> bool:
        return self._client is not None

    def listar_pastas(self) -> list[str]:
        if not self.disponivel():
            return []
        try:
            resp = self._client.list_objects_v2(
                Bucket=self.bucket_name, Delimiter="/"
            )
            return [
                p["Prefix"].strip("/")
                for p in resp.get("CommonPrefixes", [])
            ]
        except Exception as e:
            print(f"[S3] Erro ao listar pastas: {e}")
            return []

    def _gerar_urls(self, folder_prefix: str) -> list[tuple]:
        """Retorna lista de (subfolder, image_name_sem_ext, url)."""
        urls = []
        token = None
        while True:
            kwargs = {"Bucket": self.bucket_name, "Prefix": folder_prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self._client.list_objects_v2(**kwargs)
            for obj in resp.get("Contents", []):
                key = obj["Key"]
                if not key.lower().endswith((".jpg", ".jpeg", ".png", ".gif", ".webp")):
                    continue
                rel   = key.replace(folder_prefix, "")
                parts = rel.split("/")
                if len(parts) < 2:
                    continue
                subfolder  = parts[0]
                image_name = os.path.splitext(os.path.basename(key))[0]
                encoded    = urllib.parse.quote(key)
                url = f"https://{self.bucket_name}.s3.{self.aws_region}.amazonaws.com/{encoded}"
                urls.append((subfolder, image_name, url))
            if resp.get("IsTruncated"):
                token = resp.get("NextContinuationToken")
            else:
                break
        return urls

    def _orgg_url(self, folder_prefix: str) -> str | None:
        try:
            key = f"{folder_prefix}Org/orgg (1).jpeg"
            self._client.head_object(Bucket=self.bucket_name, Key=key)
            return f"https://{self.bucket_name}.s3.{self.aws_region}.amazonaws.com/{urllib.parse.quote(key)}"
        except Exception:
            return None

    @staticmethod
    def _norm(texto: str) -> str:
        return str(texto).strip().lower()

    @staticmethod
    def _norm_flex(texto: str) -> str:
        return re.sub(r"[-_.\s]", "", str(texto).strip().lower())

    def _encontrar_match(self, part_number, mapeamento: dict) -> str | None:
        if pd.isna(part_number):
            return None
        pn = self._norm(part_number)
        pn_flex = self._norm_flex(part_number)

        for img_name, urls_str in mapeamento.items():
            if self._norm(img_name) == pn:
                return urls_str
        for img_name, urls_str in mapeamento.items():
            if self._norm_flex(img_name) == pn_flex:
                return urls_str
        for img_name, urls_str in mapeamento.items():
            img_n = self._norm(img_name)
            if pn in img_n or img_n in pn:
                return urls_str
        return None

    def construir_mapeamento(self, folder_prefix: str) -> dict:
        """Retorna dict {image_name_sem_ext: 'url1 | url2 | ...'} para a pasta."""
        if not self.disponivel():
            return {}
        if not folder_prefix.endswith("/"):
            folder_prefix += "/"
        try:
            raw     = self._gerar_urls(folder_prefix)
            orgg    = self._orgg_url(folder_prefix)
            agrupado: dict = {}
            for subfolder, image_name, url in raw:
                agrupado.setdefault(image_name, {}).setdefault(subfolder, []).append(url)

            mapa = {}
            for image_name, subfolders in agrupado.items():
                ordered: list[str] = []
                for pasta in PASTAS_ORDEM:
                    ordered.extend(subfolders.get(pasta, []))
                if orgg:
                    ordered.append(orgg)
                if ordered:
                    mapa[image_name] = " | ".join(ordered)
            return mapa
        except Exception as e:
            print(f"[S3] Erro ao construir mapeamento: {e}")
            return {}

    def preencher_pictures(self, df: pd.DataFrame, folder_prefix: str,
                           col_part_number: str = "PART_NUMBER") -> pd.Series:
        """
        Dado o DataFrame final, retorna uma Series com as URLs de imagem
        correspondentes a cada PART_NUMBER. Valores não encontrados ficam ''.
        """
        if not self.disponivel() or not folder_prefix:
            return pd.Series([""] * len(df))

        print(f"\n[S3 Imagens] Construindo mapeamento para pasta: {folder_prefix}")
        mapa = self.construir_mapeamento(folder_prefix)
        print(f"[S3 Imagens] {len(mapa)} imagens mapeadas.")

        pictures = []
        for _, row in df.iterrows():
            pn  = row.get(col_part_number, "")
            url = self._encontrar_match(pn, mapa) or ""
            pictures.append(url)

        encontrados = sum(1 for u in pictures if u)
        print(f"[S3 Imagens] {encontrados}/{len(df)} PART_NUMBERs com imagens encontradas.")
        return pd.Series(pictures)


# ══════════════════════════════════════════════════════════════════════════════
#  MODELOS DE DADOS
# ══════════════════════════════════════════════════════════════════════════════

class GeminiClient:
    def __init__(self, api_key=GEMINI_API_KEY):
        self.api_key = api_key
        self.client  = genai.Client(api_key=api_key)


class ExcelRepository:
    @staticmethod
    def ler(caminho: str) -> pd.DataFrame:
        try:
            return pd.read_excel(caminho)
        except Exception as e:
            raise Exception(f"Erro ao ler Excel: {e}")

    @staticmethod
    def salvar(df: pd.DataFrame, caminho: str):
        df.to_excel(caminho, index=False)

    @staticmethod
    def mapear_colunas(df: pd.DataFrame, necessarias: list, opcionais: list = None) -> dict:
        cols_lower = [c.lower().strip() for c in df.columns]
        mapa = {}
        for col in necessarias:
            col_l = col.lower().strip()
            for i, c in enumerate(cols_lower):
                if col_l in c or c in col_l:
                    mapa[col] = df.columns[i]
                    break
            else:
                raise Exception(
                    f"Coluna obrigatória '{col}' não encontrada.\n"
                    f"Colunas disponíveis: {list(df.columns)}"
                )
        for col in (opcionais or []):
            col_l = col.lower().strip()
            for i, c in enumerate(cols_lower):
                if col_l in c or c in col_l:
                    mapa[col] = df.columns[i]
                    break
        return mapa


# ══════════════════════════════════════════════════════════════════════════════
#  SERVIÇO DE GERAÇÃO (TÍTULO / APLICAÇÃO / DESCRIÇÃO)
# ══════════════════════════════════════════════════════════════════════════════

class DescricaoService:
    def __init__(self, gemini_client: GeminiClient):
        self.client = gemini_client.client

    def _limpar(self, texto: str) -> str:
        texto = texto.replace("**", "").replace("*", "")
        texto = re.sub(r"^#{1,6}\s+", "", texto, flags=re.MULTILINE)
        remover = [
            r"(?:^|\n)Tipo de Modelo:.*?(?=\n|$)",
            r"(?:^|\n)Unidades por pacote:.*?(?=\n|$)",
            r"(?:^|\n)Garantia:.*?(?=\n|$)",
            r"(?:^|\n)Conteúdo da Embalagem:.*?(?=\n|$)",
            r"(?:^|\n)CONTEÚDO DA EMBALAGEM:.*?(?=\n|$)",
            r"(?:^|\n)C[oó]digos?\s*(?:de\s*)?Refer[eê]ncia(?:\s*Cruzada)?.*?(?=\n\n|\Z)",
            r"(?:^|\n)C[OÓ]DIGOS?\s*(?:DE\s*)?REFER[EÊ]NCIA(?:\s*CRUZADA)?.*?(?=\n\n|\Z)",
            r"(?:^|\n)C[oó]digos?\s*Variantes?.*?(?=\n\n|\Z)",
            r"(?:^|\n)Refer[eê]ncias?\s*(?:Cruzadas?|Relacionadas?).*?(?=\n\n|\Z)",
            r"(?:^|\n)Cross[\s\-]?Refer.*?(?=\n\n|\Z)",
            r"(?:^|\n)OEM\s*(?:alternativo|relacionado|equivalente)?:.*?(?=\n|$)",
            r"(?:^|\n)N[ãa]o\s*dispon[íi]vel.*?(?=\n|$)",
        ]
        for p in remover:
            texto = re.sub(p, "", texto, flags=re.IGNORECASE | re.DOTALL)
        linhas = [
            l for l in texto.split("\n")
            if not ("|" in l and l.strip().startswith("|"))
            and not ("---" in l and "|" in l)
        ]
        texto = "\n".join(linhas)
        return re.sub(r"\n{3,}", "\n\n", texto).strip()

    def _chamar_busca(self, model, user_prompt, system_instruction, temperature, tentativas=3):
        for i in range(tentativas):
            try:
                config = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                )
                r = self.client.models.generate_content(
                    model=model, contents=[user_prompt], config=config,
                )
                return self._limpar(r.text)
            except Exception as e:
                if i < tentativas - 1:
                    time.sleep(2 ** i)
                else:
                    raise e

    def buscar_aplicacao(self, nome: str, codigo: str, marca: str,
                         model="gemini-2.5-flash") -> str:
        chave = f"{nome.lower().strip()} | {codigo.lower().strip()}"
        with cache_lock:
            if chave in cache_aplicacao:
                return cache_aplicacao[chave]

        sys_instr = (
            "Você é um especialista em autopeças que SEMPRE verifica informações na web. "
            "Sua função é encontrar veículos compatíveis. NÃO invente; se não houver fontes, "
            "responda 'Aplicação não confirmada'."
        )
        prompts = [
            {
                "user": (
                    f"Busque na web e informe a aplicação EXATA desta peça:\n\n"
                    f"Produto: {nome}\nCódigo: {codigo}\nMarca: {marca}\n\n"
                    f"Retorne APENAS: 'MARCA MODELO ANO-INICIAL a ANO-FINAL - VERSÃO/MOTOR'\n"
                    f"Se não encontrar: Aplicação não confirmada - Consulte o fabricante"
                ),
                "temperature": 0.25,
            },
            {
                "user": (
                    f"Busca ampla por '{nome}' código '{codigo}' marca {marca}.\n"
                    "Retorne aplicações de fontes confiáveis. "
                    "Se não encontrar: Aplicação não confirmada - Consulte o fabricante"
                ),
                "temperature": 0.35,
            },
        ]

        ultimo = None
        for p in prompts:
            try:
                resultado = self._chamar_busca(model, p["user"], sys_instr, p["temperature"])
                ultimo = resultado
                if "aplicação não confirmada" not in resultado.lower():
                    break
            except Exception as e:
                ultimo = f"Erro: {e}"

        resultado_final = ultimo or "Aplicação não confirmada - Consulte o fabricante"
        with cache_lock:
            cache_aplicacao[chave] = resultado_final
        return resultado_final

    def normalizar_compatibilidade(self, texto_raw: str) -> str:
        if not texto_raw or not str(texto_raw).strip():
            return "Aplicação não confirmada - Consulte o fabricante"
        texto = str(texto_raw).strip()
        texto = re.sub(
            r"(?i)^(compatibilidade|aplicação|aplicacao|veículos?\s*compatíveis?)\s*[:\-]?\s*",
            "", texto,
        )
        texto = re.sub(r"\s*;\s*", "\n", texto)
        linhas = [l.strip().strip("-•*–").strip() for l in texto.split("\n") if l.strip().strip("-•*–").strip()]
        return "\n".join(linhas) if linhas else "Aplicação não confirmada - Consulte o fabricante"

    _RE_VEICULO = re.compile(
        r"^(?P<marca>[A-Za-zÀ-ú]+(?:\s+[A-Za-zÀ-ú]+)?)\s+"
        r"(?P<modelo>[A-Za-zÀ-ú0-9][\w\s\-]{0,25}?)\s+"
        r"(?P<anos>\d{4}(?:\s*(?:a|-|/)\s*\d{4})?)(?:\s*[-–]\s*.+)?$",
        re.IGNORECASE,
    )
    _MARCAS_VEICULOS = {
        "volkswagen","vw","fiat","ford","chevrolet","gm","toyota","honda",
        "hyundai","kia","nissan","mitsubishi","peugeot","renault","citroen",
        "jeep","dodge","ram","bmw","mercedes","benz","volvo","land","rover",
        "jaguar","alfa","romeo","suzuki","subaru","chery","caoa","hafei",
        "troller","agrale",
    }
    _RE_SIMBOLOS    = re.compile(r"[:/\\|<>\(\)\[\]\{\}\"\'`~^]")
    _RE_BARRA_SOLTA = re.compile(r"\s*/\s*")

    def _limpar_simbolos_titulo(self, texto: str) -> str:
        texto = self._RE_BARRA_SOLTA.sub(" ", texto)
        texto = self._RE_SIMBOLOS.sub(" ", texto)
        return re.sub(r"\s{2,}", " ", texto).strip(" -–.,")

    def _extrair_primeiro_veiculo(self, aplicacao: str) -> tuple:
        for linha in aplicacao.split("\n"):
            linha = linha.strip().strip("-•*").strip()
            if not linha or len(linha) < 6:
                continue
            lixo = ["aplicação não confirmada","consulte","erro","não encontrado","busca","código","fabricante"]
            if any(t in linha.lower() for t in lixo):
                continue
            m = self._RE_VEICULO.match(linha)
            if m:
                marca_v = m.group("marca").title()
                modelo  = m.group("modelo").strip().title()
                anos    = m.group("anos").replace(" ", "")
                return marca_v, f"{marca_v} {modelo} {anos}"
            primeira_palavra = linha.split()[0].lower()
            if primeira_palavra in self._MARCAS_VEICULOS:
                partes  = linha.split()
                marca_v = partes[0].title()
                texto   = " ".join(partes[:4]).title()
                return marca_v, texto
        return None, None

    def _nome_produto_limpo(self, nome_produto: str, marca_fabricante: str = "") -> str:
        palavras = [w for w in nome_produto.split() if not re.fullmatch(r"[\d\W]+", w)][:4]
        nome_curto = " ".join(palavras).title()
        if marca_fabricante:
            marca_norm = marca_fabricante.strip().lower()
            if nome_curto.lower().startswith(marca_norm):
                nome_curto = nome_curto[len(marca_fabricante):].strip()
        return nome_curto[:40]

    def _montar_titulo(self, nome_produto, marca_fabricante, marca_veiculo, veiculo_completo) -> str:
        nome_curto = self._nome_produto_limpo(nome_produto, "")
        if not veiculo_completo:
            return self._limpar_simbolos_titulo(nome_curto[:60])
        marca_fab_norm  = marca_fabricante.strip().lower()
        marca_veic_norm = (marca_veiculo or "").strip().lower()
        palavras_nome   = nome_curto.split()
        if (marca_fab_norm and marca_veic_norm and marca_fab_norm == marca_veic_norm
                and palavras_nome and palavras_nome[-1].lower() == marca_fab_norm):
            palavras_nome = palavras_nome[:-1]
            nome_curto = " ".join(palavras_nome)
        if (marca_fab_norm and marca_veic_norm and marca_fab_norm == marca_veic_norm
                and palavras_nome and palavras_nome[0].lower() == marca_fab_norm):
            palavras_nome = palavras_nome[1:]
            nome_curto = " ".join(palavras_nome)
        titulo = self._limpar_simbolos_titulo(f"{nome_curto} {veiculo_completo}".strip())
        if len(titulo) <= 60:
            return titulo
        veiculo_sem_ano = re.sub(r"\s+\d{4}(?:[a/-]\d{4})?$", "", veiculo_completo).strip()
        titulo = self._limpar_simbolos_titulo(f"{nome_curto} {veiculo_sem_ano}".strip())
        if len(titulo) <= 60:
            return titulo
        return titulo[:60].rsplit(" ", 1)[0].strip(" -–.,")

    def gerar_titulo(self, nome, codigo, aplicacao, marca_fabricante="", model="gemini-2.5-flash") -> str:
        marca_veiculo, veiculo_completo = self._extrair_primeiro_veiculo(aplicacao)
        if veiculo_completo:
            titulo = self._montar_titulo(nome, marca_fabricante, marca_veiculo, veiculo_completo)
            if not any(t in titulo.lower() for t in ["aplicação","busca","consulte","erro","peça com"]):
                return titulo
        sys_instr = (
            "Você cria títulos para e-commerce de autopeças no Brasil.\n"
            "REGRAS: Máx 60 chars. Estrutura: [Peça] [Marca Veículo] [Modelo] [Ano]. "
            "PROIBIDO: dois-pontos, barra, pipe, parênteses, aspas, asteriscos, hashtags. "
            "NÃO repita a marca. Retorne APENAS o título."
        )
        linhas_validas = [l.strip() for l in aplicacao.split("\n")
                          if l.strip() and "aplicação não confirmada" not in l.lower()][:3]
        user_prompt = (
            f"Produto: {nome}\nCódigo: {codigo}\n"
            f"Marca do fabricante: {marca_fabricante or 'não informada'}\n"
            f"Aplicação:\n{chr(10).join(linhas_validas) or 'Não disponível'}\n\n"
            f"Gere o título (máx 60 chars). Retorne APENAS o título."
        )
        try:
            r = self.client.models.generate_content(
                model=model, contents=[user_prompt],
                config=types.GenerateContentConfig(system_instruction=sys_instr, temperature=0.3),
            )
            titulo = self._limpar_simbolos_titulo(self._limpar(r.text.strip()).strip('"\''))
            if len(titulo) > 60:
                titulo = titulo[:60].rsplit(" ", 1)[0].strip(" -–.,")
            return titulo or self._limpar_simbolos_titulo(nome[:60])
        except Exception:
            return self._montar_titulo(nome, marca_fabricante, marca_veiculo, veiculo_completo)

    def gerar_descricao(self, nome, codigo, aplicacao, model="gemini-2.5-flash") -> str:
        sys_instr = (
            "Você cria descrições técnicas de autopeças para e-commerce. "
            "Sem asteriscos/hashtags/pipes/markdown/emojis. Texto puro. Títulos em MAIÚSCULAS. "
            "Nunca invente aplicações."
        )
        user_prompt = (
            f"Descrição COMPLETA para:\nProduto: {nome}\nCódigo: {codigo}\n\n"
            f"APLICAÇÃO VALIDADA:\n{aplicacao}\n\n"
            f"ESTRUTURA:\n1. TÍTULO E IDENTIFICAÇÃO\n2. INTRODUÇÃO\n"
            f"3. VANTAGENS\n4. AVISO IMPORTANTE\n5. APLICAÇÕES COMPATÍVEIS"
        )
        try:
            r = self.client.models.generate_content(
                model=model, contents=[user_prompt],
                config=types.GenerateContentConfig(system_instruction=sys_instr, temperature=0.7),
            )
            return self._limpar(r.text)
        except Exception as e:
            return f"ERRO ao gerar descrição: {e}"


# ══════════════════════════════════════════════════════════════════════════════
#  SERVIÇO DE COMPATIBILIDADE
# ══════════════════════════════════════════════════════════════════════════════

class CompatibilidadeService:
    def __init__(self, caminho_veiculos: str, gemini_model: str = GEMINI_MODEL,
                 api_key: str = GEMINI_API_KEY):
        self.gemini_model = gemini_model
        self._api_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{gemini_model}:generateContent?key={api_key}"
        )
        self.df_veiculos = self._carregar_veiculos(caminho_veiculos)

    def _carregar_veiculos(self, caminho: str) -> pd.DataFrame:
        try:
            df = pd.read_excel(caminho)
            print(f"  [Compatibilidade] Planilha carregada: {len(df)} registros")
        except Exception as e:
            print(f"  [Compatibilidade] AVISO: não foi possível carregar — {e}")
            return pd.DataFrame(columns=["Connect ID","Meli ID","Car name","Brand Name","Car Year"])
        df["brand_norm"] = df["Brand Name"].apply(self._norm)
        df["car_norm"]   = df["Car name"].apply(self._norm)
        df["car_flex"]   = df["Car name"].apply(self._norm_flex)
        return df

    @staticmethod
    def _norm(texto) -> str:
        return unidecode(str(texto).lower().strip()) if not pd.isna(texto) else ""

    @staticmethod
    def _norm_flex(texto) -> str:
        if pd.isna(texto):
            return ""
        t = unidecode(str(texto).lower().strip())
        return re.sub(r"[^a-z0-9]", "", t)

    def _extrair_veiculos_da_descricao(self, descricao: str) -> list:
        prompt = (
            f'Analise e extraia TODOS os veículos compatíveis.\n\nDescrição: "{descricao}"\n\n'
            'Retorne APENAS array JSON:\n'
            '[{"marca":"Chevrolet","modelo":"A10","anos":["1980"]}]\n'
            'Se não encontrar, retorne: []'
        )
        try:
            resp = requests.post(
                self._api_url,
                headers={"Content-Type": "application/json"},
                json={"contents":[{"parts":[{"text":prompt}]}],
                      "generationConfig":{"temperature":0.1,"maxOutputTokens":2000}},
                timeout=30,
            )
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            text = re.sub(r"```json\n?|```\n?", "", text).strip()
            veiculos = json.loads(text)
            if not isinstance(veiculos, list):
                veiculos = [veiculos] if isinstance(veiculos, dict) else []
            return [v for v in veiculos if isinstance(v, dict) and "marca" in v and "modelo" in v]
        except Exception as e:
            print(f"    [Compat] Erro: {e}")
            return []

    def _encontrar_meli_ids(self, info_veiculo: dict) -> list[str]:
        if not info_veiculo.get("marca") or not info_veiculo.get("modelo"):
            return []
        df = self.df_veiculos
        marca_norm  = self._norm(info_veiculo["marca"])
        modelo_norm = self._norm(info_veiculo["modelo"])
        modelo_flex = self._norm_flex(info_veiculo["modelo"])

        mask_marca = (
            (df["brand_norm"] == marca_norm) |
            df["brand_norm"].str.contains(marca_norm, na=False, regex=False) |
            df["brand_norm"].apply(lambda x: marca_norm in x)
        )
        df_f = df[mask_marca]
        if df_f.empty:
            marca_flex = self._norm_flex(info_veiculo["marca"])
            df_f = df[df["Brand Name"].apply(self._norm_flex).str.contains(marca_flex, na=False, regex=False)]
        if df_f.empty:
            return []

        idxs = []
        for idx, row in df_f.iterrows():
            car_norm = row["car_norm"]
            car_flex = row["car_flex"]
            if modelo_flex in car_flex or car_flex in modelo_flex:
                idxs.append(idx); continue
            if modelo_norm in car_norm or car_norm in modelo_norm:
                idxs.append(idx); continue
            palavras = modelo_norm.split()
            if any(p in car_norm for p in palavras if len(p) > 1):
                idxs.append(idx); continue
            nums_m = re.findall(r"\d+\.?\d*", modelo_norm)
            nums_c = re.findall(r"\d+\.?\d*", car_norm)
            if nums_m and any(n in nums_c for n in nums_m):
                lets_m = re.sub(r"[^a-z]","",modelo_norm)
                lets_c = re.sub(r"[^a-z]","",car_norm)
                if lets_m and lets_c and (lets_m in lets_c or lets_c in lets_m):
                    idxs.append(idx)

        df_f = df_f.loc[idxs]
        if df_f.empty:
            return []

        anos_validos: set = set()
        for ano_spec in info_veiculo.get("anos", []):
            try:
                ano_spec = str(ano_spec).strip()
                if "-" in ano_spec:
                    inicio, fim = ano_spec.split("-")
                    anos_validos.update(range(int(inicio.strip()), int(fim.strip())+1))
                else:
                    anos_validos.add(int(ano_spec))
            except Exception:
                pass

        if anos_validos:
            mask_ano = [idx for idx, row in df_f.iterrows()
                        if pd.notna(row["Car Year"]) and int(str(row["Car Year"]).strip()) in anos_validos]
            if mask_ano:
                df_f = df_f.loc[mask_ano]

        meli_ids = []
        for _, row in df_f.head(5).iterrows():
            mid = row.get("Meli ID")
            if mid and str(mid) not in meli_ids:
                meli_ids.append(str(mid))
        return meli_ids

    def processar_descricao(self, descricao: str) -> str:
        if not descricao or descricao.startswith("ERRO"):
            return ""
        veiculos = self._extrair_veiculos_da_descricao(descricao)
        if not veiculos:
            return ""
        todos_ids: list = []
        for v in veiculos:
            for mid in self._encontrar_meli_ids(v):
                if mid not in todos_ids:
                    todos_ids.append(mid)
            time.sleep(0.1)
        return f"[{', '.join(todos_ids)}]" if todos_ids else ""


# ══════════════════════════════════════════════════════════════════════════════
#  SERVIÇO DE CATEGORIZAÇÃO
# ══════════════════════════════════════════════════════════════════════════════

class CategorizacaoService:

    MOUNTING_TYPE_MAP = {"Dianteiro":"111290","Dianteiro e traseiro":"2171589","Traseiro":"2290317"}
    DEFAULT_VALUES = {
        "ENGINE_VALVE_TYPE":"Genérico","SIDE":"Genérico","AUTOMOTIVE_PLACEMENT_TYPE":"Genérico",
        "IS_OEM_REPLACEMENT":"Não","BRAND":"Genérico","MODEL":"Genérico",
        "PART_NUMBER":"Genérico","SELLER_SKU":"Genérico","GTIN":"Não se aplica","MPN":"Genérico",
        "ITEM_CONDITION":"Novo","WARRANTY_TYPE":"Garantia do vendedor","WARRANTY_TIME":"90 dias",
        "MATERIAL":"Não especificado","COLOR":"Padrão","SIZE":"Padrão","WEIGHT":"1",
        "HEIGHT":"1","WIDTH":"1","LENGTH":"1","VOLTAGE":"12","POWER":"1","CAPACITY":"1",
        "FUEL_TYPE":"Flex","TRANSMISSION_TYPE":"Manual","DOORS_NUMBER":"4","SEATS_NUMBER":"5",
        "VEHICLE_YEAR":"2020","ENGINE_DISPLACEMENT":"1.0","COMPATIBLE_MODELS":"Universal",
    }
    NOISE_WORDS = re.compile(
        r"\b(volkswagen|vw|audi|fiat|ford|chevrolet|gm|toyota|honda|hyundai|kia|"
        r"nissan|mitsubishi|peugeot|renault|citroen|jeep|dodge|ram|bmw|mercedes|"
        r"benz|mb|porsche|volvo|land|rover|jaguar|alfa|romeo|suzuki|subaru|"
        r"celta|gol|polo|fox|golf|jetta|passat|tiguan|t-cross|t cross|"
        r"uno|palio|siena|punto|bravo|linea|strada|ducato|doblo|mobi|argo|toro|"
        r"ka|fiesta|focus|fusion|ecosport|ranger|s10|onix|cruze|cobalt|tracker|"
        r"corsa|astra|meriva|zafira|vectra|montana|spin|"
        r"corolla|hilux|etios|yaris|sw4|rav4|camry|"
        r"civic|city|fit|hrv|crv|wrv|accord|"
        r"hb20|ix35|tucson|creta|azera|elantra|"
        r"cerato|sportage|sorento|optima|"
        r"march|versa|frontier|kicks|sentra|tiida|livina|"
        r"lancer|outlander|pajero|eclipse|"
        r"208|2008|3008|5008|307|308|c3|c4|berlingo|"
        r"duster|logan|sandero|oroch|"
        r"renegade|compass|commander|wrangler|"
        r"tsi|tdci|tfsi|tdi|hdi|flex|"
        r"[0-9]{4}|[0-9]{2}/[0-9]{2}|[0-9]\.[0-9]+|"
        r"lado\s+direito|lado\s+esquerdo|dianteiro|traseiro|superior|inferior|"
        r"conjunto|conj\.?|kit\s+de?|jogo\s+de?|par\s+de?|par\b|"
        r"original|genuino|genuíno|oem|[/-])\b",
        re.IGNORECASE,
    )
    _AUTO_DOM_KW = {
        "shock","absorber","filter","brake","suspension","engine","transmission",
        "electrical","exhaust","cooling","fuel","ignition","steering","clutch",
        "belt","bearing","gasket","sensor","injector","pump","amortecedor","filtro",
        "freio","suspensao","motor","cambio","eletrica","escapamento","arrefecimento",
        "combustivel","ignicao","direcao","embreagem","correia","rolamento","junta",
        "injetor","bomba","autopec","auto_part","car_part","vehicle","automotive",
    }

    def __init__(self, access_token: str, site_id: str = "MLB"):
        self.access_token = access_token
        self.site_id      = site_id
        self.base_url     = "https://api.mercadolibre.com"
        self._cache: dict = {}
        try:
            genai_legacy.configure(api_key=GEMINI_API_KEY)
            self._ai    = genai_legacy.GenerativeModel("gemini-2.0-flash")
            self._ai_ok = True
        except Exception:
            self._ai_ok = False

    def _headers(self):
        return {"Authorization": f"Bearer {self.access_token}"}

    def _extrair_nome_puro_regex(self, titulo: str) -> str:
        limpo = self.NOISE_WORDS.sub(" ", titulo)
        limpo = re.sub(r"\s{2,}", " ", limpo).strip()
        return " ".join(w for w in limpo.split() if len(w) > 2) or titulo

    def extrair_nome_puro(self, titulo: str) -> str:
        if not self._ai_ok:
            return self._extrair_nome_puro_regex(titulo)
        prompt = (
            f"Especialista em peças automotivas. Dado o título, retorne APENAS o nome técnico "
            f"da peça sem marca, modelo, ano, motorização, posição, Kit/Conjunto/Par.\n\n"
            f"Exemplos:\n- 'Kit Bandeja Inferior Direita VW Gol 2010' → 'Bandeja Inferior'\n"
            f"- 'Par Amortecedor Dianteiro Ford Focus 2015' → 'Amortecedor'\n\n"
            f"Título: {titulo}\n\nResponda APENAS com o nome da peça."
        )
        try:
            r = self._ai.generate_content(prompt)
            nome = r.text.strip().strip('"').strip("'")
            if len(nome.split()) <= 6 and len(nome) > 2:
                return nome
        except Exception:
            pass
        return self._extrair_nome_puro_regex(titulo)

    def _buscar_categorias(self, query: str, limit: int = 5) -> list:
        try:
            r = requests.get(
                f"{self.base_url}/sites/{self.site_id}/domain_discovery/search",
                params={"q": query.strip(), "limit": limit}, timeout=10,
            )
            r.raise_for_status()
            return r.json()
        except Exception:
            return []

    def _score_categoria(self, cat: dict, nome_puro: str) -> float:
        nome_l = nome_puro.lower()
        cat_l  = cat.get("category_name", "").lower()
        dom_l  = cat.get("domain_id", "").lower()
        score  = 0.0
        words  = set(nome_l.split())
        score += len(words & set(cat_l.split())) * 15
        for w in words:
            if w in dom_l: score += 10
        score += dom_l.count("-") * 5
        if any(kw in dom_l for kw in self._AUTO_DOM_KW):
            score += 25
        return score

    def get_category_attributes(self, category_id: str) -> list:
        try:
            r = requests.get(
                f"{self.base_url}/categories/{category_id}/attributes",
                headers=self._headers(), timeout=10,
            )
            r.raise_for_status()
            return r.json()
        except Exception:
            return []

    def get_required_fields(self, attributes: list) -> list:
        required = []
        for attr in attributes:
            if not attr.get("tags", {}).get("required"):
                continue
            field = {
                "id": attr["id"], "name": attr["name"],
                "value_type": attr.get("value_type","string"),
                "value_max_length": attr.get("value_max_length"),
                "catalog_required": attr.get("tags",{}).get("catalog_required",False),
                "has_predefined_values": bool(attr.get("values")),
            }
            if attr.get("values"):
                field["example_values"] = [{"id":v["id"],"name":v["name"]} for v in attr["values"]]
            required.append(field)
        return required

    def get_default_value(self, field_id: str, field_info: dict) -> str:
        if field_id == "MOUNTING_TYPE":
            return self.MOUNTING_TYPE_MAP["Dianteiro"]
        if field_info.get("has_predefined_values") and field_info.get("example_values"):
            first = field_info["example_values"][0]
            return first.get("name") or first.get("id") or "Genérico"
        return self.DEFAULT_VALUES.get(
            field_id, "1" if field_info.get("value_type") == "number" else "Genérico"
        )

    def analisar_produto(self, nome_puro: str) -> dict:
        melhor = self._encontrar_com_fallbacks(nome_puro)
        if not melhor:
            return {"category_id":"","category_name":"","confidence":"erro","fields":{},"error":"Nenhuma categoria encontrada"}
        attrs      = self.get_category_attributes(melhor["category_id"])
        req_fields = self.get_required_fields(attrs)
        campos     = {f["id"]: self.get_default_value(f["id"], f) for f in req_fields}
        score      = melhor.get("_score", 0)
        confidence = "alta" if score >= 30 else ("média" if score >= 15 else "baixa")
        return {"category_id":melhor["category_id"],"category_name":melhor["category_name"],
                "confidence":confidence,"fields":campos,"error":None}

    def _encontrar_com_fallbacks(self, nome_puro: str) -> dict | None:
        melhor = self.encontrar_melhor_categoria(nome_puro)
        if melhor and melhor.get("_score",0) >= 10:
            return melhor
        primeira = nome_puro.split()[0] if nome_puro.split() else ""
        if primeira and primeira.lower() != nome_puro.lower():
            cand = self.encontrar_melhor_categoria(primeira)
            if cand and cand.get("_score",0) > (melhor or {}).get("_score",0):
                melhor = cand
        if self._ai_ok and (not melhor or melhor.get("_score",0) < 20):
            melhor = self._encontrar_via_ai(nome_puro) or melhor
        if not melhor:
            for cat in self._buscar_categorias("amortecedor suspensão freio filtro"):
                melhor = cat; melhor["_score"] = 0; break
        return melhor

    def _encontrar_via_ai(self, nome_puro: str) -> dict | None:
        prompt_termo = (
            f"Especialista em autopeças. Dado o nome de uma peça, retorne APENAS o nome técnico "
            f"para buscar no MercadoLivre (1-3 palavras, sem marca, modelo, ano).\n"
            f"Peça: '{nome_puro}'\nResponda APENAS com o termo de busca."
        )
        try:
            r = self._ai.generate_content(prompt_termo)
            termo_ai = r.text.strip().strip('"\'')[:60]
        except Exception:
            return None
        if not termo_ai or termo_ai.lower() == nome_puro.lower():
            return None
        candidatas = self._buscar_categorias(termo_ai, limit=8)
        if not candidatas:
            return None
        vistas: set = set()
        todas = []
        for cat in candidatas:
            cid = cat.get("category_id")
            if cid and cid not in vistas:
                vistas.add(cid)
                cat["_score"] = self._score_categoria(cat, nome_puro)
                todas.append(cat)
        if not todas:
            return None
        todas.sort(key=lambda c: c["_score"], reverse=True)
        if todas[0]["_score"] < 15 and len(todas) > 1:
            opcoes = "\n".join(
                f"{i+1}. {c['category_id']} - {c.get('category_name','')} (domain: {c.get('domain_id','')})"
                for i,c in enumerate(todas[:5])
            )
            try:
                r2  = self._ai.generate_content(
                    f"Produto: '{nome_puro}'\nCategorias:\n{opcoes}\n\nResponda APENAS com o número."
                )
                num = int(r2.text.strip()[0]) - 1
                if 0 <= num < len(todas):
                    return todas[num]
            except Exception:
                pass
        return todas[0]

    def encontrar_melhor_categoria(self, nome_puro: str) -> dict | None:
        cache_key = nome_puro.lower().strip()
        if cache_key in self._cache:
            return self._cache[cache_key]
        palavras = nome_puro.split()
        termos   = list({
            nome_puro,
            palavras[0] if palavras else nome_puro,
            " ".join(palavras[:2]) if len(palavras) >= 2 else nome_puro,
            " ".join(palavras[:3]) if len(palavras) >= 3 else nome_puro,
        })
        todas: list = []; vistas: set = set()
        for termo in termos:
            if not termo.strip(): continue
            for cat in self._buscar_categorias(termo, limit=8):
                cid = cat.get("category_id")
                if cid and cid not in vistas:
                    vistas.add(cid)
                    cat["_score"] = self._score_categoria(cat, nome_puro)
                    todas.append(cat)
        if not todas:
            return None
        todas.sort(key=lambda c: c["_score"], reverse=True)
        self._cache[cache_key] = todas[0]
        return todas[0]


# ══════════════════════════════════════════════════════════════════════════════
#  FLUXO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

class FluxoCompleto:
    def __init__(self, gemini_client: GeminiClient, ml_token: str,
                 caminho_veiculos: str = VEICULOS_XLSX_PATH,
                 s3_service: S3ImageService = None):
        self.desc_service   = DescricaoService(gemini_client)
        self.cat_service    = CategorizacaoService(ml_token)
        self.compat_service = CompatibilidadeService(caminho_veiculos)
        self.s3_service     = s3_service or S3ImageService()
        self.excel          = ExcelRepository()

    def _mapear(self, df: pd.DataFrame) -> dict:
        return self.excel.mapear_colunas(
            df,
            necessarias=["nome do produto", "código do fabricante"],
            opcionais=["marca ou fabricante", "preço", "estoque", "compatibilidade"],
        )

    # ── Ajuste de preço ───────────────────────────────────────────────────────

    @staticmethod
    def _converter_preco(valor):
        """Converte valores como 'R$ 1.234,56', '10,50' ou 1234.56 em float.
        Retorna None se não for possível converter."""
        if pd.isna(valor):
            return None
        if isinstance(valor, (int, float)):
            return float(valor)
        s = str(valor).strip()
        s = re.sub(r"(?i)r\$\s*", "", s).strip()
        if not s:
            return None
        if "," in s and "." in s:
            # Formato brasileiro: 1.234,56
            s = s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return None

    def _ajustar_precos(self, serie, ajuste_pct: float = 0.0,
                        ajuste_fixo: float = 0.0) -> list:
        """
        Aplica o ajuste em cada preço:
            novo = preco * (1 + pct/100) + fixo
        Os ajustes são independentes (pode vir só %, só fixo, ambos ou nenhum).
        Valores não numéricos são mantidos como estão.
        """
        ajustados = []
        nao_convertidos = 0
        for v in serie:
            num = self._converter_preco(v)
            if num is None:
                ajustados.append(v)
                if pd.notna(v) and str(v).strip() not in ("", "nan", "None"):
                    nao_convertidos += 1
                continue
            novo = num * (1 + ajuste_pct / 100.0) + ajuste_fixo
            ajustados.append(round(novo, 2))
        if nao_convertidos:
            print(f"  [Preço] ⚠️ {nao_convertidos} valor(es) não numéricos mantidos sem ajuste.")
        return ajustados

    def _processar_produto(self, idx: int, row: pd.Series, mapa: dict):
        nome   = str(row[mapa["nome do produto"]]).strip()
        codigo = str(row[mapa["código do fabricante"]]).strip()
        marca_col = mapa.get("marca ou fabricante")
        marca = str(row[marca_col]).strip() if marca_col and marca_col in row.index else ""

        compat_col = mapa.get("compatibilidade")
        compat_raw = ""
        if compat_col and compat_col in row.index:
            val = row[compat_col]
            if pd.notna(val) and str(val).strip() not in ("", "nan", "None"):
                compat_raw = str(val).strip()

        if compat_raw:
            aplicacao    = self.desc_service.normalizar_compatibilidade(compat_raw)
            fonte_compat = "planilha"
        else:
            aplicacao    = self.desc_service.buscar_aplicacao(nome, codigo, marca)
            fonte_compat = "web"

        print(f"[{idx+1}] {nome} | {codigo} | compat={fonte_compat}")

        time.sleep(0.05)
        titulo    = self.desc_service.gerar_titulo(nome, codigo, aplicacao, marca_fabricante=marca)
        time.sleep(0.05)
        descricao = self.desc_service.gerar_descricao(nome, codigo, aplicacao)
        time.sleep(0.05)
        nome_puro = self.cat_service.extrair_nome_puro(nome)
        analise   = self.cat_service.analisar_produto(nome_puro)

        category_id = analise.get("category_id", "")
        confidence  = analise.get("confidence", "")
        campos      = analise.get("fields", {})

        if analise.get("error"):
            print(f"  ⚠️  [{idx+1}] Categorização: {analise['error']}")
        else:
            print(f"  ✅ [{idx+1}] Categoria: {analise.get('category_name','')} ({category_id})")

        if marca:  campos["BRAND"]       = marca
        if codigo: campos["PART_NUMBER"] = codigo

        return idx, titulo, descricao, category_id, confidence, campos, fonte_compat

    def processar_df(self, df: pd.DataFrame, mapa: dict, max_workers: int = 6) -> list:
        TIMEOUT = 420; CHECK = 30
        resultados = [None] * len(df)
        tarefas    = [(idx, row, mapa) for idx, row in df.iterrows()]
        inicio_real: dict = {}
        inicio_lock = threading.Lock()

        def _run(*args):
            with inicio_lock:
                inicio_real[args[0]] = time.time()
            return self._processar_produto(*args)

        executor = ThreadPoolExecutor(max_workers=max_workers)
        futures  = {executor.submit(_run, *t): t[0] for t in tarefas}
        pendentes = set(futures.keys())

        try:
            with tqdm(total=len(futures), desc="Processando", unit="prod") as pbar:
                while pendentes:
                    done, _ = concurrent.futures.wait(
                        pendentes, timeout=CHECK,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    pendentes -= done
                    for f in done:
                        idx = futures[f]
                        try:
                            i, titulo, descricao, cat_id, conf, campos, fonte = f.result()
                            resultados[i] = (titulo, descricao, cat_id, conf, campos, fonte)
                        except Exception as e:
                            print(f"\n[ERRO] Produto {idx+1}: {e}")
                            resultados[idx] = ("Título não gerado","Descrição não gerada","","erro",{},"erro")
                        pbar.update(1)
                    agora = time.time()
                    travados = {f for f in pendentes if futures[f] in inicio_real
                                and agora - inicio_real[futures[f]] > TIMEOUT}
                    for f in travados:
                        idx = futures[f]
                        print(f"\n[TIMEOUT] Produto {idx+1} — pulando.")
                        resultados[idx] = ("Título não gerado (timeout)","Descrição não gerada (timeout)","","erro",{},"timeout")
                        f.cancel(); pendentes.discard(f); pbar.update(1)
        finally:
            executor.shutdown(wait=False)

        for i, r in enumerate(resultados):
            if r is None:
                resultados[i] = ("Título não gerado","Descrição não gerada","","","","")
        return resultados

    def processar_compatibilidade_ids(self, descricoes: list) -> list:
        print("\n[Compatibilidade IDs] Iniciando cruzamento com planilha de veículos...")
        ids = []
        total = len(descricoes)
        for i, desc in enumerate(descricoes):
            print(f"  [CompatID {i+1}/{total}]", end=" ", flush=True)
            resultado = self.compat_service.processar_descricao(desc)
            qtd = len(resultado.split(",")) if resultado else 0
            print(f"→ {qtd} IDs encontrados")
            ids.append(resultado)
            time.sleep(0.3)
        print("[Compatibilidade IDs] Concluído.\n")
        return ids

    def executar(self, caminho_entrada: str, s3_folder: str = "",
                 ajuste_pct: float = 0.0, ajuste_fixo: float = 0.0) -> str:
        print(f"\nLendo: {caminho_entrada}")
        df = self.excel.ler(caminho_entrada)
        print(f"Produtos encontrados: {len(df)}")
        mapa = self._mapear(df)

        col_preco   = mapa.get("preço")
        col_estoque = mapa.get("estoque")
        col_codigo  = mapa["código do fabricante"]
        col_marca   = mapa.get("marca ou fabricante")

        df = df[
            df[col_codigo].notna() &
            (df[col_codigo].astype(str).str.strip() != "")
        ].reset_index(drop=True)
        print(f"Produtos com código válido: {len(df)}")

        # Etapa 1: títulos, descrições, categorias
        resultados = self.processar_df(df, mapa)

        # Etapa 2: compatibilidade IDs
        descricoes_geradas = [r[1] for r in resultados]
        compat_ids         = self.processar_compatibilidade_ids(descricoes_geradas)

        # Etapa 3: imagens S3
        pictures_series = pd.Series([""] * len(df))
        if s3_folder and self.s3_service.disponivel():
            # Monta um df temporário com os PART_NUMBERs para fazer o match
            df_temp = pd.DataFrame({"PART_NUMBER": df[col_codigo].values})
            pictures_series = self.s3_service.preencher_pictures(df_temp, s3_folder)

        # Etapa 4: ajuste de preço (opcional)
        aplicar_ajuste = bool(ajuste_pct or ajuste_fixo)
        if col_preco:
            if aplicar_ajuste:
                partes = []
                if ajuste_pct:
                    partes.append(f"+{ajuste_pct:g}%")
                if ajuste_fixo:
                    partes.append(f"+R$ {ajuste_fixo:.2f}")
                print(f"\n[Preço] Aplicando ajuste: {' e '.join(partes)} sobre a coluna de preço.")
                precos_finais = self._ajustar_precos(df[col_preco], ajuste_pct, ajuste_fixo)
            else:
                precos_finais = df[col_preco].values
        else:
            precos_finais = [""] * len(df)
            if aplicar_ajuste:
                print("\n[Preço] ⚠️ Ajuste configurado, mas a coluna de preço não foi encontrada na planilha.")

        # Monta planilha de saída
        todos_campos: set = set()
        for r in resultados:
            todos_campos.update(r[4].keys())
        COLUNAS_FIXAS  = {"BRAND","PART_NUMBER"}
        colunas_extras = sorted(todos_campos - COLUNAS_FIXAS)

        saida = pd.DataFrame()
        saida["family_name"]            = [r[0] for r in resultados]
        saida["category_id"]            = [r[2] for r in resultados]
        saida["price"]                  = precos_finais
        saida["available_quantity"]     = df[col_estoque].values if col_estoque else ""
        saida["pictures"]               = pictures_series.values
        saida["PART_NUMBER"]            = df[col_codigo].values
        saida["BRAND"]                  = df[col_marca].values   if col_marca   else ""
        saida["description"]            = [r[1] for r in resultados]
        saida["compatibilidade_id"]     = compat_ids
        saida["category_confidence"]    = [r[3] for r in resultados]
        saida["compatibilidade_origem"] = [r[5] for r in resultados]

        for field_id in colunas_extras:
            saida[field_id] = [r[4].get(field_id, "") for r in resultados]

        base          = os.path.splitext(caminho_entrada)[0]
        caminho_saida = f"{base}_anuncios_prontos.xlsx"
        self.excel.salvar(saida, caminho_saida)

        alta    = sum(1 for r in resultados if r[3] == "alta")
        media   = sum(1 for r in resultados if r[3] == "média")
        baixa   = sum(1 for r in resultados if r[3] == "baixa")
        com_ids = sum(1 for c in compat_ids if c)
        com_img = sum(1 for p in pictures_series if p)

        print(f"\nConfiança ML: Alta={alta} Média={media} Baixa={baixa}")
        print(f"Compatibilidade IDs: Com IDs={com_ids}  Sem IDs={len(compat_ids)-com_ids}")
        print(f"Imagens S3: Com imagem={com_img}  Sem imagem={len(df)-com_img}")
        if col_preco and aplicar_ajuste:
            print(f"Preços ajustados: {len(df)} linha(s) processadas.")
        print(f"Arquivo salvo: {os.path.abspath(caminho_saida)}")
        return caminho_saida


# ══════════════════════════════════════════════════════════════════════════════
#  INTERFACE GRÁFICA — REDESENHADA (laranja + roxo + branco)
# ══════════════════════════════════════════════════════════════════════════════

# ── Paleta de cores ────────────────────────────────────────────────────────────
C_BG        = "#12101A"   # fundo principal — quase preto
C_SURFACE   = "#1C1828"   # superfície de cards
C_BORDER    = "#2D2840"   # bordas sutis
C_ORANGE    = "#FF6B1A"   # laranja primário
C_ORANGE_H  = "#FF8C45"   # laranja hover
C_PURPLE    = "#7B2FBE"   # roxo primário
C_PURPLE_H  = "#9B4FDE"   # roxo hover
C_PURPLE_LT = "#3D2060"   # roxo escuro para tags/badges
C_WHITE     = "#F0EBF8"   # texto principal
C_MUTED     = "#8A8099"   # texto secundário
C_SUCCESS   = "#3DDC84"   # verde sucesso
C_WARN      = "#FFD166"   # amarelo aviso
C_ERROR     = "#FF4D6D"   # vermelho erro
C_TERM_BG   = "#0D0B14"   # fundo do terminal
C_TERM_FG   = "#D4C8E8"   # texto do terminal


class AutocompleteEntry(tk.Frame):
    """Campo de texto com dropdown de sugestões."""
    def __init__(self, parent, placeholder="", **kwargs):
        super().__init__(parent, bg=C_SURFACE, **kwargs)
        self.placeholder = placeholder
        self._suggestions: list = []
        self._dropdown_win = None

        self.var = tk.StringVar()
        self.entry = tk.Entry(
            self, textvariable=self.var,
            font=("Segoe UI", 10), bg="#1C1828", fg=C_WHITE,
            insertbackground=C_ORANGE, relief=tk.FLAT,
            bd=0, highlightthickness=2,
            highlightbackground=C_BORDER, highlightcolor=C_ORANGE,
        )
        self.entry.pack(fill=tk.X, ipady=8, padx=2, pady=2)
        self._set_placeholder()

        self.var.trace_add("write", self._on_change)
        self.entry.bind("<FocusIn>",  self._on_focus_in)
        self.entry.bind("<FocusOut>", self._on_focus_out)
        self.entry.bind("<Return>",   lambda e: self._close_dropdown())
        self.entry.bind("<Escape>",   lambda e: self._close_dropdown())

    def _set_placeholder(self):
        if not self.var.get():
            self.entry.config(fg=C_MUTED)
            self.entry.insert(0, self.placeholder)

    def _on_focus_in(self, _):
        if self.entry.get() == self.placeholder:
            self.entry.delete(0, tk.END)
            self.entry.config(fg=C_WHITE)

    def _on_focus_out(self, _):
        self._close_dropdown()
        if not self.var.get():
            self._set_placeholder()

    def get(self) -> str:
        val = self.var.get()
        return "" if val == self.placeholder else val

    def set(self, value: str):
        self.entry.delete(0, tk.END)
        self.entry.config(fg=C_WHITE)
        self.entry.insert(0, value)

    def set_suggestions(self, suggestions: list):
        self._suggestions = sorted(suggestions)

    def _on_change(self, *_):
        typed = self.var.get().lower()
        if typed == self.placeholder.lower() or not typed:
            self._close_dropdown(); return
        hits = [s for s in self._suggestions if typed in s.lower()]
        if hits:
            self._show_dropdown(hits[:12])
        else:
            self._close_dropdown()

    def _show_dropdown(self, items: list):
        self._close_dropdown()
        x = self.entry.winfo_rootx()
        y = self.entry.winfo_rooty() + self.entry.winfo_height()
        w = self.entry.winfo_width()

        self._dropdown_win = tk.Toplevel(self)
        self._dropdown_win.wm_overrideredirect(True)
        self._dropdown_win.wm_geometry(f"{w}x{min(len(items)*28, 250)}+{x}+{y}")
        self._dropdown_win.config(bg=C_BORDER)

        lb = tk.Listbox(
            self._dropdown_win,
            font=("Segoe UI", 9), bg="#201C30", fg=C_WHITE,
            selectbackground=C_PURPLE, selectforeground=C_WHITE,
            relief=tk.FLAT, bd=0, activestyle="none",
            highlightthickness=0,
        )
        lb.pack(fill=tk.BOTH, expand=True)
        for item in items:
            lb.insert(tk.END, item)
        lb.bind("<ButtonRelease-1>", lambda e: self._pick(lb))
        lb.bind("<Return>", lambda e: self._pick(lb))

    def _pick(self, lb):
        sel = lb.curselection()
        if sel:
            self.set(lb.get(sel[0]))
        self._close_dropdown()

    def _close_dropdown(self):
        if self._dropdown_win:
            try: self._dropdown_win.destroy()
            except Exception: pass
            self._dropdown_win = None


class StatusBadge(tk.Frame):
    """Pequeno badge colorido para exibir status."""
    def __init__(self, parent, text="", color=C_MUTED, **kwargs):
        super().__init__(parent, bg=C_SURFACE, **kwargs)
        self.lbl = tk.Label(
            self, text=text, font=("Segoe UI", 8, "bold"),
            bg=color, fg=C_WHITE, padx=8, pady=2,
        )
        self.lbl.pack()

    def update(self, text: str, color: str):
        self.lbl.config(text=text, bg=color)


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Gerador de Anúncios — Autopeças")
        # Ajusta a geometria inicial conforme o monitor disponível
        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        win_w = min(1100, scr_w - 80)
        win_h = min(880, scr_h - 100)
        pos_x = max((scr_w - win_w) // 2, 0)
        pos_y = max((scr_h - win_h) // 2 - 20, 0)
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.configure(bg=C_BG)
        self.root.minsize(760, 560)

        self._arquivo_entrada    = ""
        self._caminho_veiculos   = VEICULOS_XLSX_PATH
        self._s3_service         = S3ImageService()

        self._build_ui()
        self._carregar_pastas_s3()
        self._log_boas_vindas()

    # ── Construção da UI ──────────────────────────────────────────────────────

    def _build_ui(self):
        self._build_header()
        body = tk.Frame(self.root, bg=C_BG)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 16))
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(1, weight=1)

        self._build_left_panel(body)
        self._build_right_panel(body)
        self._build_footer()

    def _build_header(self):
        hdr = tk.Frame(self.root, bg=C_PURPLE, pady=0)
        hdr.pack(fill=tk.X)

        # Linha decorativa laranja
        tk.Frame(hdr, bg=C_ORANGE, height=4).pack(fill=tk.X)

        inner = tk.Frame(hdr, bg=C_PURPLE, pady=14)
        inner.pack(fill=tk.X)

        tk.Label(
            inner,
            text="⚙  GERADOR DE ANÚNCIOS — AUTOPEÇAS",
            font=("Segoe UI", 16, "bold"),
            bg=C_PURPLE, fg=C_WHITE,
        ).pack(side=tk.LEFT, padx=20)

        self._status_badge = tk.Label(
            inner, text="● AGUARDANDO",
            font=("Segoe UI", 9, "bold"),
            bg=C_PURPLE_LT, fg=C_WARN,
            padx=10, pady=4,
        )
        self._status_badge.pack(side=tk.RIGHT, padx=20)

    def _build_left_panel(self, parent):
        # Container externo fixo no grid
        container = tk.Frame(parent, bg=C_SURFACE, bd=0)
        container.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 8), pady=8)

        # Canvas + Scrollbar para o conteúdo rolar em monitores menores
        canvas = tk.Canvas(
            container, bg=C_SURFACE, highlightthickness=0, bd=0,
        )
        vsb = tk.Scrollbar(
            container, orient="vertical", command=canvas.yview,
            bg=C_BORDER, troughcolor=C_BG, width=10,
        )
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Frame interno que recebe todos os widgets (o "left" original)
        left = tk.Frame(canvas, bg=C_SURFACE)
        left_id = canvas.create_window((0, 0), window=left, anchor="nw")

        def _on_left_configure(_=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_configure(event):
            # Faz o frame interno ocupar toda a largura do canvas
            canvas.itemconfig(left_id, width=event.width)

        left.bind("<Configure>", _on_left_configure)
        canvas.bind("<Configure>", _on_canvas_configure)

        # Scroll com a roda do mouse apenas quando o cursor está sobre o painel
        def _on_mousewheel(event):
            if event.num == 4:        # Linux scroll up
                canvas.yview_scroll(-3, "units")
            elif event.num == 5:      # Linux scroll down
                canvas.yview_scroll(3, "units")
            else:                     # Windows / macOS
                canvas.yview_scroll(int(-1 * (event.delta / 120)) * 3, "units")

        def _bind_wheel(_):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)
            canvas.bind_all("<Button-4>", _on_mousewheel)
            canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind_wheel(_):
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        canvas.bind("<Enter>", _bind_wheel)
        canvas.bind("<Leave>", _unbind_wheel)

        # ── Título do painel ──
        self._section_title(left, "CONFIGURAÇÕES")

        # ── Arquivo de entrada ──
        self._section_label(left, "1. Planilha de entrada (Part Start)")
        self._arquivo_label = tk.Label(
            left, text="Nenhum arquivo selecionado",
            font=("Segoe UI", 8), bg=C_SURFACE, fg=C_MUTED,
            wraplength=260, justify=tk.LEFT,
        )
        self._arquivo_label.pack(anchor="w", padx=16, pady=(0, 4))
        self._btn(left, "📂  Selecionar Planilha", self._selecionar_planilha,
                  color=C_ORANGE, hover=C_ORANGE_H)

        self._sep(left)

        # ── Pasta S3 ──
        self._section_label(left, "2. Pasta S3 das imagens")
        tk.Label(
            left, text="Digite ou selecione a pasta no S3:",
            font=("Segoe UI", 8), bg=C_SURFACE, fg=C_MUTED,
        ).pack(anchor="w", padx=16, pady=(0, 4))

        self._s3_entry = AutocompleteEntry(left, placeholder="ex: AUTOPECAS/")
        self._s3_entry.pack(fill=tk.X, padx=16, pady=(0, 4))

        s3_status_row = tk.Frame(left, bg=C_SURFACE)
        s3_status_row.pack(fill=tk.X, padx=16, pady=(0, 4))
        self._s3_status = tk.Label(
            s3_status_row, text="Verificando S3...",
            font=("Segoe UI", 8), bg=C_SURFACE, fg=C_MUTED,
        )
        self._s3_status.pack(side=tk.LEFT)
        self._btn_small(s3_status_row, "↻ Recarregar pastas", self._carregar_pastas_s3)

        self._sep(left)

        # ── Veículos ──
        self._section_label(left, "3. Planilha de veículos (opcional)")
        self._veiculos_label = tk.Label(
            left,
            text=os.path.basename(self._caminho_veiculos) if os.path.exists(self._caminho_veiculos) else "Não encontrada",
            font=("Segoe UI", 8), bg=C_SURFACE, fg=C_MUTED,
            wraplength=260, justify=tk.LEFT,
        )
        self._veiculos_label.pack(anchor="w", padx=16, pady=(0, 4))
        self._btn(left, "📋  Selecionar veiculos.xlsx", self._selecionar_veiculos,
                  color=C_PURPLE, hover=C_PURPLE_H)

        self._sep(left)

        # ── PASTAS_ORDEM (editável) ──
        self._section_label(left, "4. Ordem das pastas de imagem")
        tk.Label(
            left,
            text="Separadas por vírgula (ex: BRANCA,TITLE,INTEREST,LUVA)",
            font=("Segoe UI", 8), bg=C_SURFACE, fg=C_MUTED, wraplength=260,
        ).pack(anchor="w", padx=16, pady=(0, 4))

        self._pastas_var = tk.StringVar(value=", ".join(PASTAS_ORDEM))
        pastas_entry = tk.Entry(
            left, textvariable=self._pastas_var,
            font=("Segoe UI", 9), bg="#1C1828", fg=C_WHITE,
            insertbackground=C_ORANGE, relief=tk.FLAT, bd=0,
            highlightthickness=2, highlightbackground=C_BORDER,
            highlightcolor=C_ORANGE,
        )
        pastas_entry.pack(fill=tk.X, padx=16, ipady=7, pady=(0, 8))

        self._sep(left)

        # ── Ajuste de preço (opcional) ──
        self._section_label(left, "5. Ajuste de preço (opcional)")
        tk.Label(
            left,
            text="Marque o que deseja aplicar sobre a coluna de preço.\n"
                 "Fórmula: preço × (1 + %/100) + valor fixo",
            font=("Segoe UI", 8), bg=C_SURFACE, fg=C_MUTED,
            wraplength=260, justify=tk.LEFT,
        ).pack(anchor="w", padx=16, pady=(0, 6))

        # Linha 1 — porcentagem
        self._pct_check_var = tk.BooleanVar(value=False)
        self._pct_valor_var = tk.StringVar(value="35")
        row_pct = tk.Frame(left, bg=C_SURFACE)
        row_pct.pack(fill=tk.X, padx=16, pady=(0, 4))
        chk_pct = tk.Checkbutton(
            row_pct, text="Aplicar porcentagem",
            variable=self._pct_check_var,
            command=self._toggle_ajuste_preco,
            font=("Segoe UI", 9), bg=C_SURFACE, fg=C_WHITE,
            activebackground=C_SURFACE, activeforeground=C_WHITE,
            selectcolor=C_BG, highlightthickness=0, bd=0,
            cursor="hand2",
        )
        chk_pct.pack(side=tk.LEFT)
        tk.Label(row_pct, text="%", font=("Segoe UI", 9, "bold"),
                 bg=C_SURFACE, fg=C_ORANGE).pack(side=tk.RIGHT, padx=(4, 0))
        self._pct_entry = tk.Entry(
            row_pct, textvariable=self._pct_valor_var, width=7,
            font=("Segoe UI", 9), bg="#1C1828", fg=C_WHITE,
            insertbackground=C_ORANGE, relief=tk.FLAT, bd=0,
            highlightthickness=2, highlightbackground=C_BORDER,
            highlightcolor=C_ORANGE, justify=tk.RIGHT,
            disabledbackground="#171322", disabledforeground=C_MUTED,
            state=tk.DISABLED,
        )
        self._pct_entry.pack(side=tk.RIGHT, ipady=4)

        # Linha 2 — valor fixo
        self._fixo_check_var = tk.BooleanVar(value=False)
        self._fixo_valor_var = tk.StringVar(value="30")
        row_fixo = tk.Frame(left, bg=C_SURFACE)
        row_fixo.pack(fill=tk.X, padx=16, pady=(0, 4))
        chk_fixo = tk.Checkbutton(
            row_fixo, text="Aplicar valor fixo",
            variable=self._fixo_check_var,
            command=self._toggle_ajuste_preco,
            font=("Segoe UI", 9), bg=C_SURFACE, fg=C_WHITE,
            activebackground=C_SURFACE, activeforeground=C_WHITE,
            selectcolor=C_BG, highlightthickness=0, bd=0,
            cursor="hand2",
        )
        chk_fixo.pack(side=tk.LEFT)
        self._fixo_entry = tk.Entry(
            row_fixo, textvariable=self._fixo_valor_var, width=7,
            font=("Segoe UI", 9), bg="#1C1828", fg=C_WHITE,
            insertbackground=C_ORANGE, relief=tk.FLAT, bd=0,
            highlightthickness=2, highlightbackground=C_BORDER,
            highlightcolor=C_ORANGE, justify=tk.RIGHT,
            disabledbackground="#171322", disabledforeground=C_MUTED,
            state=tk.DISABLED,
        )
        self._fixo_entry.pack(side=tk.RIGHT, ipady=4)
        tk.Label(row_fixo, text="R$", font=("Segoe UI", 9, "bold"),
                 bg=C_SURFACE, fg=C_ORANGE).pack(side=tk.RIGHT, padx=(0, 4))

        # Resumo dinâmico do ajuste
        self._preco_resumo = tk.Label(
            left, text="Nenhum ajuste será aplicado.",
            font=("Segoe UI", 8, "italic"), bg=C_SURFACE, fg=C_MUTED,
            wraplength=260, justify=tk.LEFT,
        )
        self._preco_resumo.pack(anchor="w", padx=16, pady=(2, 12))
        self._pct_valor_var.trace_add("write", lambda *_: self._atualizar_resumo_preco())
        self._fixo_valor_var.trace_add("write", lambda *_: self._atualizar_resumo_preco())

        # ── Botão principal ──
        self._run_btn = tk.Button(
            left,
            text="▶   PROCESSAR PLANILHA",
            command=self._iniciar_processamento,
            font=("Segoe UI", 12, "bold"),
            bg=C_ORANGE, fg=C_WHITE, activebackground=C_ORANGE_H,
            relief=tk.FLAT, cursor="hand2", pady=12,
        )
        self._run_btn.pack(fill=tk.X, padx=16, pady=(0, 16))
        self._run_btn.bind("<Enter>", lambda _: self._run_btn.config(bg=C_ORANGE_H))
        self._run_btn.bind("<Leave>", lambda _: self._run_btn.config(bg=C_ORANGE))

        # ── Progresso ──
        self._progress = ttk.Progressbar(left, mode="indeterminate", length=260)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TProgressbar", troughcolor=C_BG, background=C_ORANGE,
                         lightcolor=C_ORANGE, darkcolor=C_ORANGE_H)
        self._progress.pack(padx=16, pady=(0, 8))

        # ── Stats cards ──
        stats_frame = tk.Frame(left, bg=C_SURFACE)
        stats_frame.pack(fill=tk.X, padx=16, pady=(0, 16))
        self._stat_widgets: dict = {}
        for key, label in [("produtos","Produtos"), ("imagens","Com imagem"),
                             ("alta","Conf. Alta"), ("ids","Com IDs ML")]:
            col = tk.Frame(stats_frame, bg=C_BG, padx=8, pady=6)
            col.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
            tk.Label(col, text="—", font=("Segoe UI", 15, "bold"),
                     bg=C_BG, fg=C_ORANGE).pack()
            tk.Label(col, text=label, font=("Segoe UI", 7),
                     bg=C_BG, fg=C_MUTED).pack()
            self._stat_widgets[key] = col.winfo_children()[0]

    def _build_right_panel(self, parent):
        right = tk.Frame(parent, bg=C_SURFACE)
        right.grid(row=0, column=1, rowspan=2, sticky="nsew", pady=8)
        right.grid_rowconfigure(1, weight=1)

        title_row = tk.Frame(right, bg=C_SURFACE)
        title_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 0))
        tk.Label(
            title_row, text="LOG DE EXECUÇÃO",
            font=("Segoe UI", 10, "bold"),
            bg=C_SURFACE, fg=C_WHITE,
        ).pack(side=tk.LEFT)
        tk.Button(
            title_row, text="limpar",
            command=lambda: self.txt.delete("1.0", tk.END),
            font=("Segoe UI", 8), bg=C_BORDER, fg=C_MUTED,
            relief=tk.FLAT, cursor="hand2", padx=8,
        ).pack(side=tk.RIGHT)

        log_frame = tk.Frame(right, bg=C_TERM_BG)
        log_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        right.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(0, weight=1)
        log_frame.grid_columnconfigure(0, weight=1)

        sb = tk.Scrollbar(log_frame, bg=C_BORDER, troughcolor=C_BG)
        sb.grid(row=0, column=1, sticky="ns")

        self.txt = tk.Text(
            log_frame, wrap=tk.WORD, yscrollcommand=sb.set,
            font=("Cascadia Code", 9) if self._font_exists("Cascadia Code") else ("Consolas", 9),
            bg=C_TERM_BG, fg=C_TERM_FG,
            insertbackground=C_ORANGE,
            relief=tk.FLAT, padx=12, pady=10,
            selectbackground=C_PURPLE_LT,
        )
        self.txt.grid(row=0, column=0, sticky="nsew")
        sb.config(command=self.txt.yview)

        # Tags de cor para o log
        self.txt.tag_config("ok",      foreground=C_SUCCESS)
        self.txt.tag_config("warn",    foreground=C_WARN)
        self.txt.tag_config("error",   foreground=C_ERROR)
        self.txt.tag_config("orange",  foreground=C_ORANGE)
        self.txt.tag_config("purple",  foreground="#C084FC")
        self.txt.tag_config("muted",   foreground=C_MUTED)
        self.txt.tag_config("title",   foreground=C_WHITE, font=("Consolas", 9, "bold"))

    def _build_footer(self):
        footer = tk.Frame(self.root, bg=C_BORDER, height=1)
        footer.pack(fill=tk.X)
        bar = tk.Frame(self.root, bg=C_BG, pady=6)
        bar.pack(fill=tk.X)
        tk.Label(
            bar,
            text=f"Gemini Model: {GEMINI_MODEL}   |   S3 Bucket: {S3_BUCKET_NAME}   |   "
                 f"Pastas de imagem: {', '.join(PASTAS_ORDEM)}",
            font=("Segoe UI", 8), bg=C_BG, fg=C_MUTED,
        ).pack(side=tk.LEFT, padx=16)

    # ── Helpers de UI ─────────────────────────────────────────────────────────

    @staticmethod
    def _font_exists(name: str) -> bool:
        import tkinter.font as tkfont
        try: return name in tkfont.families()
        except Exception: return False

    def _section_title(self, parent, text: str):
        f = tk.Frame(parent, bg=C_PURPLE, pady=8)
        f.pack(fill=tk.X)
        tk.Label(f, text=text, font=("Segoe UI", 10, "bold"),
                 bg=C_PURPLE, fg=C_WHITE).pack(side=tk.LEFT, padx=16)

    def _section_label(self, parent, text: str):
        tk.Label(
            parent, text=text,
            font=("Segoe UI", 9, "bold"),
            bg=C_SURFACE, fg=C_ORANGE,
        ).pack(anchor="w", padx=16, pady=(12, 4))

    def _sep(self, parent):
        tk.Frame(parent, bg=C_BORDER, height=1).pack(fill=tk.X, padx=16, pady=4)

    def _btn(self, parent, text, command, color=C_PURPLE, hover=C_PURPLE_H):
        b = tk.Button(
            parent, text=text, command=command,
            font=("Segoe UI", 9, "bold"),
            bg=color, fg=C_WHITE, activebackground=hover,
            relief=tk.FLAT, cursor="hand2", pady=8,
        )
        b.pack(fill=tk.X, padx=16, pady=(0, 8))
        b.bind("<Enter>", lambda _: b.config(bg=hover))
        b.bind("<Leave>", lambda _: b.config(bg=color))

    def _btn_small(self, parent, text, command):
        b = tk.Button(
            parent, text=text, command=command,
            font=("Segoe UI", 8), bg=C_BORDER, fg=C_MUTED,
            activebackground=C_PURPLE_LT, relief=tk.FLAT, cursor="hand2",
            padx=6, pady=2,
        )
        b.pack(side=tk.RIGHT)

    # ── Ajuste de preço — helpers ─────────────────────────────────────────────

    def _toggle_ajuste_preco(self):
        self._pct_entry.config(
            state=tk.NORMAL if self._pct_check_var.get() else tk.DISABLED)
        self._fixo_entry.config(
            state=tk.NORMAL if self._fixo_check_var.get() else tk.DISABLED)
        self._atualizar_resumo_preco()

    @staticmethod
    def _parse_num(texto: str) -> float | None:
        """Converte '35', '35,5' ou '35.5' em float. None se inválido."""
        s = str(texto).strip().replace(",", ".")
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def _obter_ajustes(self) -> tuple:
        """Retorna (pct, fixo, erro). erro é None quando tudo está ok."""
        pct = fixo = 0.0
        if self._pct_check_var.get():
            v = self._parse_num(self._pct_valor_var.get())
            if v is None:
                return 0.0, 0.0, "Porcentagem inválida. Use apenas números (ex: 35 ou 35,5)."
            pct = v
        if self._fixo_check_var.get():
            v = self._parse_num(self._fixo_valor_var.get())
            if v is None:
                return 0.0, 0.0, "Valor fixo inválido. Use apenas números (ex: 30 ou 29,90)."
            fixo = v
        return pct, fixo, None

    def _atualizar_resumo_preco(self):
        pct, fixo, erro = self._obter_ajustes()
        if erro:
            self._preco_resumo.config(text=f"⚠ {erro}", fg=C_WARN)
            return
        if not pct and not fixo:
            self._preco_resumo.config(text="Nenhum ajuste será aplicado.", fg=C_MUTED)
            return
        partes = []
        if pct:
            partes.append(f"+{pct:g}%")
        if fixo:
            partes.append(f"+R$ {fixo:.2f}".replace(".", ","))
        exemplo = round(100 * (1 + pct / 100.0) + fixo, 2)
        self._preco_resumo.config(
            text=f"Ajuste: {' e '.join(partes)}  →  ex: R$ 100,00 vira "
                 f"R$ {exemplo:.2f}".replace(".", ","),
            fg=C_SUCCESS,
        )

    # ── Log colorido ──────────────────────────────────────────────────────────

    def _log(self, msg: str, tag: str = ""):
        def _do():
            self.txt.insert(tk.END, msg + "\n", tag)
            self.txt.see(tk.END)
        self.root.after(0, _do)

    def _log_boas_vindas(self):
        self._log("━" * 58, "purple")
        self._log("  GERADOR DE ANÚNCIOS DE AUTOPEÇAS — FLUXO COMPLETO", "title")
        self._log("━" * 58, "purple")
        self._log("")
        self._log("FLUXO:", "orange")
        self._log("  1. Lê planilha Part Start", "muted")
        self._log("  2. Gera título / aplicação / descrição via Gemini", "muted")
        self._log("  3. Categoriza no MercadoLivre", "muted")
        self._log("  4. Cruza veículos com veiculos.xlsx → compatibilidade_id", "muted")
        self._log("  5. Busca URLs de imagens no S3 → preenche 'pictures'", "muted")
        self._log("  6. Aplica ajuste de preço (% e/ou valor fixo, se marcado)", "muted")
        self._log("  7. Exporta planilha final *_anuncios_prontos.xlsx", "muted")
        self._log("")
        self._log("COLUNA COMPATIBILIDADE (opcional):", "orange")
        self._log("  Se preenchida, usa os dados diretamente (sem busca na web).", "muted")
        self._log("")
        self._log("AJUSTE DE PREÇO (opcional):", "orange")
        self._log("  Marque % e/ou valor fixo na seção 5. Cada um é independente", "muted")
        self._log("  e os números podem ser alterados. Fórmula:", "muted")
        self._log("  novo preço = preço × (1 + %/100) + valor fixo", "muted")
        self._log("")
        self._log("IMAGENS S3:", "orange")
        self._log("  Informe a pasta S3 acima. O PART_NUMBER é usado para", "muted")
        self._log("  encontrar as imagens correspondentes.", "muted")
        self._log(f"  Ordem das pastas: {', '.join(PASTAS_ORDEM)}", "muted")
        self._log("")
        self._log("Sistema pronto. Configure e clique em PROCESSAR.", "ok")
        self._log("")

    # ── Ações ─────────────────────────────────────────────────────────────────

    def _selecionar_planilha(self):
        arquivo = filedialog.askopenfilename(
            title="Selecione a planilha Part Start",
            filetypes=[("Excel","*.xlsx *.xls"),("Todos","*.*")],
        )
        if arquivo:
            self._arquivo_entrada = arquivo
            nome = os.path.basename(arquivo)
            self._arquivo_label.config(text=nome, fg=C_SUCCESS)
            self._log(f"📂 Planilha selecionada: {nome}", "ok")

    def _selecionar_veiculos(self):
        arquivo = filedialog.askopenfilename(
            title="Selecione veiculos.xlsx",
            filetypes=[("Excel","*.xlsx *.xls"),("Todos","*.*")],
        )
        if arquivo:
            self._caminho_veiculos = arquivo
            self._veiculos_label.config(text=os.path.basename(arquivo), fg=C_SUCCESS)
            self._log(f"📋 Veículos: {os.path.basename(arquivo)}", "ok")

    def _carregar_pastas_s3(self):
        def _run():
            if not self._s3_service.disponivel():
                self.root.after(0, lambda: self._s3_status.config(
                    text="S3 não configurado (verifique .env)", fg=C_ERROR))
                return
            self.root.after(0, lambda: self._s3_status.config(
                text="Carregando pastas...", fg=C_WARN))
            pastas = self._s3_service.listar_pastas()
            if pastas:
                self.root.after(0, lambda: (
                    self._s3_entry.set_suggestions(pastas),
                    self._s3_status.config(
                        text=f"✓ {len(pastas)} pasta(s) disponíveis", fg=C_SUCCESS),
                ))
            else:
                self.root.after(0, lambda: self._s3_status.config(
                    text="Nenhuma pasta encontrada no S3", fg=C_MUTED))
        threading.Thread(target=_run, daemon=True).start()

    def _atualizar_pastas_ordem(self):
        global PASTAS_ORDEM
        raw = self._pastas_var.get()
        novas = [p.strip().upper() for p in raw.split(",") if p.strip()]
        if novas:
            PASTAS_ORDEM[:] = novas

    def _atualizar_stat(self, key: str, value):
        if key in self._stat_widgets:
            self._stat_widgets[key].config(text=str(value))

    def _set_status(self, text: str, color: str = C_WARN):
        self._status_badge.config(text=f"● {text}", fg=color)

    def _iniciar_processamento(self):
        if not self._arquivo_entrada:
            self._log("❌ Selecione a planilha de entrada antes de continuar.", "error")
            return
        if not GEMINI_API_KEY:
            self._log("❌ GEMINI_API_KEY não definida no .env!", "error")
            return

        # Valida e captura o ajuste de preço
        ajuste_pct, ajuste_fixo, erro_preco = self._obter_ajustes()
        if erro_preco:
            self._log(f"❌ {erro_preco}", "error")
            return

        self._atualizar_pastas_ordem()
        s3_folder = self._s3_entry.get().strip()

        if ajuste_pct or ajuste_fixo:
            partes = []
            if ajuste_pct:
                partes.append(f"+{ajuste_pct:g}%")
            if ajuste_fixo:
                partes.append(f"+R$ {ajuste_fixo:.2f}")
            self._log(f"💰 Ajuste de preço ativado: {' e '.join(partes)}", "orange")
        else:
            self._log("💰 Sem ajuste de preço (valores originais mantidos).", "muted")

        self._run_btn.config(state=tk.DISABLED)
        self._progress.start(10)
        self._set_status("PROCESSANDO", C_WARN)

        def _run():
            try:
                gemini_client = GeminiClient(GEMINI_API_KEY)
                s3_svc        = S3ImageService()
                fluxo = FluxoCompleto(
                    gemini_client, ML_ACCESS_TOKEN,
                    caminho_veiculos=self._caminho_veiculos,
                    s3_service=s3_svc,
                )

                import builtins
                _orig = builtins.print
                def _print_gui(*args, **kwargs):
                    msg = " ".join(str(a) for a in args)
                    tag = ("ok" if "✅" in msg else
                           "warn" if "⚠️" in msg else
                           "error" if "❌" in msg or "ERRO" in msg else "")
                    self._log(msg, tag)
                    _orig(*args, **kwargs)
                builtins.print = _print_gui

                saida = fluxo.executar(
                    self._arquivo_entrada,
                    s3_folder=s3_folder,
                    ajuste_pct=ajuste_pct,
                    ajuste_fixo=ajuste_fixo,
                )

                builtins.print = _orig

                # Tenta ler stats da planilha gerada
                try:
                    df_out = pd.read_excel(saida)
                    self.root.after(0, lambda: (
                        self._atualizar_stat("produtos", len(df_out)),
                        self._atualizar_stat("imagens", df_out["pictures"].astype(bool).sum()),
                        self._atualizar_stat("alta", (df_out.get("category_confidence","") == "alta").sum()),
                        self._atualizar_stat("ids", df_out["compatibilidade_id"].astype(bool).sum()),
                    ))
                except Exception:
                    pass

                self.root.after(0, lambda: (
                    self._log(f"\n✅ CONCLUÍDO!", "ok"),
                    self._log(f"   {saida}", "orange"),
                    self._set_status("CONCLUÍDO", C_SUCCESS),
                ))
            except Exception as e:
                self.root.after(0, lambda: (
                    self._log(f"\n❌ ERRO: {e}", "error"),
                    self._set_status("ERRO", C_ERROR),
                ))
            finally:
                self.root.after(0, lambda: (
                    self._progress.stop(),
                    self._run_btn.config(state=tk.NORMAL),
                ))

        threading.Thread(target=_run, daemon=True).start()

    def run(self):
        self.root.mainloop()


def main():
    app = App()
    app.run()


if __name__ == "__main__":
    main()