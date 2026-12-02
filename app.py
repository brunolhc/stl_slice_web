"""
app.py - Interface web (Flask) para o STL Slicer, com barra de progresso.

Rodar localmente:   python app.py          (http://localhost:5000)
Produção (Render):  gunicorn app:app       (veja o Dockerfile; use 1 worker)

Fluxo: POST /fatiar valida e salva os STL, inicia o processamento em segundo plano e
devolve um job_id. A página consulta GET /status/<job_id> para atualizar a barra.

Variáveis de ambiente (opcionais):
    MAX_UPLOAD_MB   tamanho máximo total do upload em MB          (padrão: 200)
    MAX_VOXELS      limite de voxels somando todos os volumes     (padrão: 60000000)
    JOB_TTL_MIN     minutos até apagar os resultados gerados      (padrão: 60)
"""
import io
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from tempfile import gettempdir

import numpy as np
from flask import (Flask, Response, abort, jsonify, render_template, request,
                   send_from_directory)
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from stl_slicer import fatiar_stl_detalhado

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
MAX_VOXELS = int(os.environ.get("MAX_VOXELS", "60000000"))
JOB_TTL_S = int(os.environ.get("JOB_TTL_MIN", "60")) * 60

BASE_DIR = Path(gettempdir()) / "stl_slicer_jobs"
BASE_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# Estado dos jobs em memória (requer 1 worker do gunicorn; ver Dockerfile).
JOBS = {}
JOBS_LOCK = threading.Lock()
PROCESS_LOCK = threading.Lock()  # um fatiamento por vez: protege os 512 MB do plano free


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _atualizar(job_id, **campos):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(campos)


def limpar_jobs_antigos():
    """Apaga resultados antigos (o disco do Render é efêmero) e o estado em memória."""
    agora = time.time()
    with JOBS_LOCK:
        ativos = {j for j, d in JOBS.items() if d["estado"] in ("fila", "processando")}
        for j in [j for j, d in JOBS.items()
                  if j not in ativos and agora - d["criado"] > JOB_TTL_S]:
            del JOBS[j]
    for pasta in BASE_DIR.iterdir():
        try:
            if (pasta.is_dir() and pasta.name not in ativos
                    and agora - pasta.stat().st_mtime > JOB_TTL_S):
                shutil.rmtree(pasta, ignore_errors=True)
        except OSError:
            pass


def _numero(valor, tipo, nome):
    valor = (valor or "").strip().replace(",", ".")
    if not valor:
        raise ValueError(f"Preencha o campo: {nome}.")
    try:
        return int(float(valor)) if tipo is int else float(valor)
    except ValueError:
        raise ValueError(f"Valor inválido em: {nome}.")


def _processar(job_id, caminhos, formato, espacamento, n_fatias, eixo, pixel):
    """Roda em thread: fatia, atualiza o progresso e registra o resultado ou o erro."""
    job_dir = BASE_DIR / job_id
    _atualizar(job_id, estado="fila", mensagem="Aguardando outro processamento terminar…")
    try:
        with PROCESS_LOCK:
            _atualizar(job_id, estado="processando", mensagem="Iniciando…")

            def progresso(frac, msg):
                _atualizar(job_id, progresso=round(float(frac), 4), mensagem=msg)

            gerados, resumo = fatiar_stl_detalhado(
                caminhos, formato, espacamento, n_fatias, eixo, pixel,
                job_dir / "out", MAX_VOXELS, progresso,
                dir_previa=job_dir / "preview")

        resumo["arquivos"] = [
            {"nome": g.name,
             "origem": c.name,
             "tamanho_mb": round(g.stat().st_size / 1e6, 2),
             "url": f"/download/{job_id}/{g.name}"}
            for g, c in zip(gerados, caminhos)
        ]
        resumo["formato"] = formato
        _atualizar(job_id, estado="concluido", progresso=1.0,
                   mensagem="Concluído", resultado=resumo)
    except Exception as e:
        if not isinstance(e, ValueError):
            app.logger.exception("Falha no fatiamento")
        msg = str(e) if isinstance(e, ValueError) else (
            "Não foi possível processar os arquivos. Verifique se são STLs válidos "
            "e tente um espaçamento maior.")
        shutil.rmtree(job_dir / "out", ignore_errors=True)
        _atualizar(job_id, estado="erro", erro=msg)
    finally:
        shutil.rmtree(job_dir / "in", ignore_errors=True)  # não guarda os STL enviados


# --------------------------------------------------------------------------- #
# Rotas
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return render_template("index.html", max_mb=MAX_UPLOAD_MB)


@app.get("/healthz")
def healthz():
    return "ok", 200


@app.post("/fatiar")
def fatiar():
    limpar_jobs_antigos()
    job_id = uuid.uuid4().hex
    job_dir = BASE_DIR / job_id
    try:
        # ---- arquivos ----
        enviados = [f for f in request.files.getlist("arquivos") if f and f.filename]
        if not 1 <= len(enviados) <= 2:
            raise ValueError("Envie 1 ou 2 arquivos .stl.")

        caminhos = []
        for i, f in enumerate(enviados, start=1):
            nome = secure_filename(f.filename)
            if not nome.lower().endswith(".stl"):
                raise ValueError(f"'{f.filename}' não é um arquivo .stl.")
            pasta_in = job_dir / "in" / str(i)  # subpasta evita conflito de nomes iguais
            pasta_in.mkdir(parents=True, exist_ok=True)
            destino = pasta_in / nome
            f.save(destino)
            caminhos.append(destino)

        # ---- parâmetros ----
        modo = request.form.get("modo")
        espacamento = n_fatias = None
        if modo == "espacamento":
            espacamento = _numero(request.form.get("espacamento"), float, "Espaçamento")
        elif modo == "n_fatias":
            n_fatias = _numero(request.form.get("n_fatias"), int, "Número de fatias")
        else:
            raise ValueError("Escolha: informar o espaçamento OU o número de fatias.")

        formato = request.form.get("formato", "nii")
        if formato not in ("nii", "nrrd"):
            raise ValueError("Formato de saída inválido.")
        eixo = request.form.get("eixo", "z")
        if eixo not in ("x", "y", "z"):
            raise ValueError("Eixo inválido.")
        pixel_txt = (request.form.get("pixel") or "").strip()
        pixel = _numero(pixel_txt, float, "Tamanho do pixel") if pixel_txt else None
        if pixel is not None and pixel <= 0:
            raise ValueError("O tamanho do pixel deve ser > 0.")
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        return jsonify(ok=False, erro=str(e)), 400

    with JOBS_LOCK:
        JOBS[job_id] = {"estado": "fila", "progresso": 0.0, "mensagem": "Enviado",
                        "criado": time.time()}
    threading.Thread(
        target=_processar, daemon=True,
        args=(job_id, caminhos, formato, espacamento, n_fatias, eixo, pixel)).start()
    return jsonify(ok=True, job_id=job_id), 202


@app.get("/status/<job_id>")
def status(job_id):
    with JOBS_LOCK:
        job = dict(JOBS.get(job_id) or {})
    if not job:
        return jsonify(ok=False, estado="desconhecido",
                       erro="Processamento não encontrado (o servidor pode ter reiniciado). "
                            "Envie os arquivos novamente."), 404
    job.pop("criado", None)
    return jsonify(ok=job["estado"] != "erro", **job)


def _job_valido(job_id):
    return len(job_id) == 32 and all(c in "0123456789abcdef" for c in job_id)


@app.get("/slice/<job_id>/<int:k>")
def fatia_png(job_id, k):
    """PNG da fatia k. ?i=0|1 -> volume de cada arquivo; ?i=s -> sobreposição (2 arquivos)."""
    if not _job_valido(job_id):
        abort(404)
    with JOBS_LOCK:
        job = JOBS.get(job_id) or {}
    res = job.get("resultado")
    if job.get("estado") != "concluido" or not res or not 0 <= k < res["n_fatias"]:
        abort(404)

    eixo = "xyz".index(res["eixo"])
    pasta = BASE_DIR / job_id / "preview"
    qual = request.args.get("i", "0")

    def corte(idx):
        vol = np.load(pasta / f"vol_{idx}.npy", mmap_mode="r")
        fatia = np.asarray(np.take(vol, k, axis=eixo)).astype(bool)
        del vol
        return fatia.T[::-1]  # (u, v) -> linhas = v (crescendo para cima), colunas = u

    try:
        if qual == "s":
            a, b = corte(0), corte(1)
            rgb = np.zeros(a.shape + (3,), np.uint8)
            rgb[a & ~b] = (255, 80, 80)    # só arquivo 1
            rgb[b & ~a] = (60, 200, 120)   # só arquivo 2
            rgb[a & b] = (255, 220, 60)    # interseção
            img = Image.fromarray(rgb, "RGB")
        elif qual in ("0", "1") and int(qual) < len(res["arquivos"]):
            img = Image.fromarray(corte(int(qual)).astype(np.uint8) * 255, "L")
        else:
            abort(404)
    except FileNotFoundError:
        abort(404)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return Response(buf.getvalue(), mimetype="image/png",
                    headers={"Cache-Control": "private, max-age=3600"})


@app.get("/download/<job_id>/<nome>")
def download(job_id, nome):
    if not _job_valido(job_id):
        abort(404)
    pasta = BASE_DIR / job_id / "out"
    return send_from_directory(pasta, secure_filename(nome), as_attachment=True)


@app.errorhandler(RequestEntityTooLarge)
def arquivo_grande(_):
    return jsonify(ok=False, erro=f"Upload maior que o limite de {MAX_UPLOAD_MB} MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
