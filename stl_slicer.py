#!/usr/bin/env python3
"""
stl_slicer.py - Fatiamento (slicing) 3D de 1 ou 2 arquivos STL em volumes .nii ou .nrrd

Os arquivos são fatiados JUNTOS: todos compartilham a mesma grade 3D (mesma caixa
delimitadora combinada, mesmo espaçamento, mesmo número de fatias). Assim, os volumes
de saída ficam perfeitamente alinhados entre si. Gera 1 volume (máscara binária 0/1)
por STL de entrada.

Informe o espaçamento entre fatias OU o número de fatias:
  - espaçamento -> número de fatias = ceil(comprimento_no_eixo / espaçamento)
  - nº de fatias -> espaçamento      = comprimento_no_eixo / nº_de_fatias

Método: cada plano de corte intersecta os triângulos da malha, gerando segmentos; o interior
é preenchido pela paridade de cruzamentos (par-ímpar) em cada linha de pixels. Antes de
fatiar, buracos na malha (arestas de borda) são fechados automaticamente, porque um buraco
deixa o contorno aberto e faz o preenchimento "vazar" nas fatias que o atravessam.

Dependências (sem trimesh/scipy):
    pip install numpy pillow nibabel pynrrd

Exemplos:
    python stl_slicer.py femur.stl tibia.stl --espacamento 0.5 --formato nii
    python stl_slicer.py peca.stl --n-fatias 200 --formato nrrd --eixo z --saida resultados/
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

EIXOS = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------- #
# Cálculo de espaçamento / número de fatias
# --------------------------------------------------------------------------- #
def calcular_fatiamento(comprimento, espacamento=None, n_fatias=None):
    """Recebe espaçamento OU n_fatias e devolve (n_fatias, espacamento)."""
    if (espacamento is None) == (n_fatias is None):
        raise ValueError("Informe o espaçamento OU o número de fatias (apenas um dos dois).")
    if espacamento is not None:
        if espacamento <= 0:
            raise ValueError("O espaçamento deve ser > 0.")
        n = max(1, math.ceil(comprimento / espacamento - 1e-9))
        return n, float(espacamento)
    if int(n_fatias) < 1:
        raise ValueError("O número de fatias deve ser >= 1.")
    n = int(n_fatias)
    return n, comprimento / n


# --------------------------------------------------------------------------- #
# Leitura de STL (binário ou ASCII) -> array float32 (n_triângulos, 3, 3)
# --------------------------------------------------------------------------- #
def ler_stl(caminho):
    caminho = str(caminho)
    tamanho = Path(caminho).stat().st_size
    if tamanho >= 84:
        with open(caminho, "rb") as f:
            f.seek(80)
            n = int(np.frombuffer(f.read(4), dtype="<u4")[0])
        if 84 + 50 * n == tamanho:  # STL binário (o cabeçalho pode até começar com "solid")
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            mm = np.memmap(caminho, dtype=rec, mode="r", offset=84, shape=(n,))
            tri = np.ascontiguousarray(mm["v"], dtype=np.float32)
            del mm
            tri = _validar(tri, caminho)
            return tri
    texto = Path(caminho).read_bytes().decode("latin-1")
    v = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", texto)
    if not v or len(v) % 3:
        raise ValueError(f"Arquivo STL inválido ou vazio: {Path(caminho).name}")
    return _validar(np.array(v, dtype=np.float32).reshape(-1, 3, 3), caminho)


def _validar(tri, caminho):
    if len(tri) == 0:
        raise ValueError(f"Malha vazia: {Path(caminho).name}")
    if not np.isfinite(tri).all():
        raise ValueError(f"A malha contém coordenadas inválidas (NaN/inf): {Path(caminho).name}")
    return tri


# --------------------------------------------------------------------------- #
# Reparo: fechamento de buracos
# --------------------------------------------------------------------------- #
_C1, _C2, _C3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9)


def _ids_vertices(tri):
    """Funde vértices idênticos. Retorna (ids int32 (n,3), posição da 1ª ocorrência de cada vértice)."""
    n = len(tri)
    bits = tri.reshape(-1, 3).view(np.uint32)  # vista, sem cópia
    h = bits[:, 0].astype(np.uint64) * _C1
    h ^= bits[:, 1].astype(np.uint64) * _C2
    h ^= bits[:, 2].astype(np.uint64) * _C3
    h ^= h >> np.uint64(29)
    ordem = np.argsort(h)
    hs = h[ordem]
    del h
    novo = np.empty(len(hs), dtype=bool)
    novo[0] = True
    np.not_equal(hs[1:], hs[:-1], out=novo[1:])
    del hs
    ids_ord = np.cumsum(novo, dtype=np.int32) - 1
    inv = np.empty(len(ordem), dtype=np.int32)
    inv[ordem] = ids_ord
    primeira = ordem[novo]
    return inv.reshape(n, 3), primeira


def fechar_buracos(tri):
    """
    Fecha buracos (laços de arestas usadas por uma única face) com um leque de triângulos a
    partir do centróide de cada laço. Retorna (tri_novo, info).
    """
    n = len(tri)
    F, primeira = _ids_vertices(tri)
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]).astype(np.uint32)   # aresta e = coluna*n + face
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]]).astype(np.uint32)
    del F
    chave = (np.minimum(a, b).astype(np.uint64) << np.uint64(32)) | np.maximum(a, b).astype(np.uint64)
    ordem = np.argsort(chave)
    ks = chave[ordem]
    del chave
    novo = np.empty(len(ks), dtype=bool)
    novo[0] = True
    np.not_equal(ks[1:], ks[:-1], out=novo[1:])
    inicio = np.flatnonzero(novo)
    tam = np.diff(np.append(inicio, len(ks)))
    del ks, novo
    eb = ordem[inicio[tam == 1]]  # arestas de borda
    info = {"arestas_borda": int(len(eb)), "arestas_nao_manifold": int((tam > 2).sum()),
            "buracos": 0, "triangulos_adicionados": 0}
    del ordem, inicio, tam
    if len(eb) == 0:
        return tri, info

    pares = list(zip(a[eb].tolist(), b[eb].tolist()))
    prox = {}
    for x, y in pares:
        prox.setdefault(x, []).append(y)
    vertices = tri.reshape(-1, 3)
    usados, novos = set(), []
    for x0, y0 in pares:
        if (x0, y0) in usados:
            continue
        laco, x, y = [x0], x0, y0
        usados.add((x, y))
        while y != x0:
            laco.append(y)
            cand = [c for c in prox.get(y, []) if (y, c) not in usados]
            if not cand:
                break  # cadeia aberta: fecha ligando ao início
            usados.add((y, cand[0]))
            x, y = y, cand[0]
        if len(laco) < 3:
            continue
        L = vertices[primeira[laco]]                       # (m, 3) float32
        c = L.astype(np.float64).mean(0).astype(np.float32)
        Ln = np.roll(L, -1, axis=0)
        # a face existente percorre x->y; a tampa percorre y->x (superfície consistente)
        novos.append(np.stack([Ln, L, np.broadcast_to(c, L.shape)], axis=1))
        info["buracos"] += 1
    if novos:
        extra = np.concatenate(novos).astype(np.float32)
        info["triangulos_adicionados"] = int(len(extra))
        tri = np.concatenate([tri, extra])
    return tri, info


# --------------------------------------------------------------------------- #
# Grade comum
# --------------------------------------------------------------------------- #
def definir_grade(tris, eixo, espacamento=None, n_fatias=None, pixel=None):
    """Grade 3D compartilhada, ordenada como (x, y, z). Retorna shape, spacing, origem."""
    mn = np.min([t.reshape(-1, 3).min(0) for t in tris], axis=0).astype(np.float64)
    mx = np.max([t.reshape(-1, 3).max(0) for t in tris], axis=0).astype(np.float64)
    extensao = mx - mn

    n_eixo, esp_eixo = calcular_fatiamento(extensao[eixo], espacamento, n_fatias)
    pixel = float(pixel) if pixel else esp_eixo  # tamanho do pixel no plano da fatia

    shape, spacing, origem = np.zeros(3, int), np.zeros(3), np.zeros(3)
    for d in range(3):
        if d == eixo:
            n, s = n_eixo, esp_eixo
        else:
            s = pixel
            n = max(1, math.ceil(extensao[d] / s - 1e-9))
        shape[d], spacing[d] = n, s
        # centraliza a grade na caixa; origem = centro do primeiro voxel
        origem[d] = mn[d] - (n * s - extensao[d]) / 2 + s / 2
    return shape, spacing, origem


# --------------------------------------------------------------------------- #
# Slicing / rasterização (paridade de cruzamentos)
# --------------------------------------------------------------------------- #
def fatiar_volume(tri, shape, spacing, origem, eixo, progresso=None):
    """
    Corta a malha em planos paralelos e preenche o interior (regra par-ímpar).
    Retorna (volume uint8 (nx,ny,nz), abertas), onde `abertas` mapeia fatia -> nº de linhas
    com número ímpar de cruzamentos (indício de contorno aberto).
    Um vértice exatamente sobre o plano conta como "acima" (regra consistente entre triângulos).
    """
    u, v = [d for d in range(3) if d != eixo]
    A, U, V = tri[:, :, eixo], tri[:, :, u], tri[:, :, v]
    amin = A.min(1).astype(np.float64)
    amax = A.max(1).astype(np.float64)
    dz, z0 = float(spacing[eixo]), float(origem[eixo])
    nk, nu, nv = int(shape[eixo]), int(shape[u]), int(shape[v])
    su, sv = float(spacing[u]), float(spacing[v])
    u0, v0 = float(origem[u]), float(origem[v])

    # intervalo de fatias de cada triângulo (com folga de 1; o teste exato vem depois)
    k0 = np.floor((amin - z0) / dz).astype(np.int64)
    k1 = np.floor((amax - z0) / dz).astype(np.int64) + 1
    del amin, amax
    pares_total = int(np.maximum(np.minimum(k1, nk - 1) - np.maximum(k0, 0) + 1, 0).sum())
    bloco = int(min(32, max(1, nk * 300_000 // max(pares_total, 1))))  # limita a memória por bloco

    vol = np.zeros(shape, np.uint8)
    abertas = {}
    for ka in range(0, nk, bloco):
        kb = min(nk, ka + bloco)
        if progresso:
            progresso(ka / nk)
        sel = np.flatnonzero((k1 >= ka) & (k0 < kb))
        if len(sel) == 0:
            continue
        lo = np.maximum(k0[sel], ka)
        hi = np.minimum(k1[sel], kb - 1)
        c = np.maximum(hi - lo + 1, 0)
        tid = np.repeat(sel, c)
        kk = np.repeat(lo, c) + (np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c))
        zp = z0 + kk * dz
        a = A[tid].astype(np.float64)
        abaixo = a < zp[:, None]
        ns = abaixo.sum(1)
        ok = (ns > 0) & (ns < 3)
        tid, kk, zp, a, abaixo = tid[ok], kk[ok], zp[ok], a[ok], abaixo[ok]
        m = len(tid)
        if m == 0:
            continue
        uu, vv = U[tid].astype(np.float64), V[tid].astype(np.float64)
        r = np.arange(m)
        pu, pv = np.zeros((m, 3)), np.zeros((m, 3))
        cruza = np.zeros((m, 3), dtype=bool)
        for e, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            c_ = abaixo[:, i] != abaixo[:, j]
            ib = np.where(abaixo[:, i], i, j)  # vértice abaixo do plano primeiro:
            ia = np.where(abaixo[:, i], j, i)  # cálculo idêntico nos dois triângulos vizinhos
            za, zb = a[r, ib], a[r, ia]
            t = (zp - za) / np.where(c_, zb - za, 1.0)
            pu[:, e] = uu[r, ib] + t * (uu[r, ia] - uu[r, ib])
            pv[:, e] = vv[r, ib] + t * (vv[r, ia] - vv[r, ib])
            cruza[:, e] = c_
        e1 = np.argmax(cruza, axis=1)
        cruza[r, e1] = False
        e2 = np.argmax(cruza, axis=1)
        u1, v1, u2, v2 = pu[r, e1], pv[r, e1], pu[r, e2], pv[r, e2]

        # linhas de pixels (v = v0 + j*sv) cruzadas por cada segmento: vmin <= vj < vmax
        j0 = np.maximum(np.ceil((np.minimum(v1, v2) - v0) / sv).astype(np.int64), 0)
        j1 = np.minimum(np.ceil((np.maximum(v1, v2) - v0) / sv).astype(np.int64) - 1, nv - 1)
        cj = np.maximum(j1 - j0 + 1, 0)
        sg = np.repeat(r, cj)
        jj = np.repeat(j0, cj) + (np.arange(int(cj.sum())) - np.repeat(np.cumsum(cj) - cj, cj))
        vj = v0 + jj * sv
        uc = u1[sg] + (vj - v1[sg]) * (u2[sg] - u1[sg]) / (v2[sg] - v1[sg])
        col = np.clip(np.ceil((uc - u0) / su).astype(np.int64), 0, nu)
        flat = ((kk[sg] - ka) * nv + jj) * (nu + 1) + col
        cnt = np.bincount(flat, minlength=(kb - ka) * nv * (nu + 1)).reshape(kb - ka, nv, nu + 1)
        impares = ((cnt.sum(2) & 1) == 1).sum(1)
        par = (np.cumsum(cnt, axis=2) & 1)[:, :, :nu].astype(np.uint8)  # (fatias, v, u)
        for q in range(kb - ka):
            if impares[q]:
                abertas[ka + q] = int(impares[q])
            idx = [slice(None)] * 3
            idx[eixo] = ka + q
            vol[tuple(idx)] = par[q].T  # (u, v)
    if progresso:
        progresso(1.0)
    return vol, abertas


# --------------------------------------------------------------------------- #
# Saída
# --------------------------------------------------------------------------- #
def salvar_volume(volume, caminho, formato, spacing, origem):
    if formato == "nii":
        import nibabel as nib
        affine = np.diag([*spacing, 1.0])
        affine[:3, 3] = origem
        img = nib.Nifti1Image(volume, affine)
        img.header.set_data_dtype(np.uint8)
        img.header.set_xyzt_units("mm")
        nib.save(img, str(caminho))
    else:  # nrrd
        import nrrd
        cabecalho = {
            "space": "right-anterior-superior",
            "space directions": np.diag(spacing),
            "space origin": np.asarray(origem),
            "kinds": ["domain", "domain", "domain"],
            "encoding": "gzip",
        }
        nrrd.write(str(caminho), volume, cabecalho)


# --------------------------------------------------------------------------- #
# Função principal
# --------------------------------------------------------------------------- #
def fatiar_stl_detalhado(arquivos, formato="nii", espacamento=None, n_fatias=None,
                         eixo="z", pixel=None, saida=".", max_voxels=None,
                         progresso=None, dir_previa=None, reparar=True):
    """
    Igual a `fatiar_stl`, mas devolve (caminhos, resumo) e aceita `max_voxels`
    (levanta ValueError se a grade 3D ultrapassar esse total; protege a memória).

    Fatia 1 ou 2 STLs juntos e salva um volume por STL.

    Parâmetros
    ----------
    arquivos    : lista com 1 ou 2 caminhos .stl
    formato     : "nii" ou "nrrd"
    espacamento : espaçamento entre fatias (mm)  -- OU --
    n_fatias    : número de fatias
    eixo        : "x", "y" ou "z" (direção do empilhamento das fatias)
    pixel       : tamanho do pixel no plano (mm). Padrão = espaçamento entre fatias.
    saida       : pasta de saída
    max_voxels  : limite opcional de voxels somando todos os volumes de saída
    progresso   : callback opcional progresso(fracao_0_a_1, mensagem)
    dir_previa  : se informado, salva cada volume como vol_<i>.npy nessa pasta
                  (usado pela interface web para a pré-visualização das fatias)
    reparar     : fecha buracos da malha antes de fatiar (padrão: True)

    Retorna: (lista de caminhos gerados [mesmo tamanho de `arquivos`], resumo: dict)
    """
    def _p(frac, msg):
        if progresso:
            progresso(min(1.0, frac), msg)

    arquivos = [Path(a) for a in arquivos]
    if not 1 <= len(arquivos) <= 2:
        raise ValueError("Informe 1 ou 2 arquivos .stl.")
    if formato not in ("nii", "nrrd"):
        raise ValueError("Formato deve ser 'nii' ou 'nrrd'.")
    for a in arquivos:
        if not a.is_file() or a.suffix.lower() != ".stl":
            raise ValueError(f"Arquivo STL inválido: {a}")

    eixo_i = EIXOS[eixo.lower()]
    _p(0.0, "Lendo as malhas…")
    tris = [ler_stl(a) for a in arquivos]
    shape, spacing, origem = definir_grade(tris, eixo_i, espacamento, n_fatias, pixel)

    total_voxels = int(np.prod(shape, dtype=np.int64))
    if max_voxels and total_voxels * len(arquivos) > max_voxels:
        raise ValueError(
            f"A grade resultante ({tuple(int(x) for x in shape)} = {total_voxels:,} voxels por "
            f"volume) excede o limite de {max_voxels:,} voxels no total. "
            "Use um espaçamento maior, menos fatias ou um pixel maior.")

    print(f"Eixo de fatiamento : {eixo.lower()}")
    print(f"Nº de fatias       : {shape[eixo_i]}")
    print(f"Espaçamento (mm)   : {spacing[eixo_i]:.6g}")
    print(f"Grade (x,y,z)      : {tuple(int(s) for s in shape)}  "
          f"voxel = {tuple(round(float(s), 6) for s in spacing)} mm")

    pasta = Path(saida)
    pasta.mkdir(parents=True, exist_ok=True)

    N = len(arquivos)
    gerados, preenchidos, avisos = [], [], []
    for i, arq in enumerate(arquivos, start=1):
        base, faixa = 0.05 + 0.95 * (i - 1) / N, 0.95 / N
        tri = tris[i - 1]
        tris[i - 1] = None  # libera a referência da lista (economiza memória)

        if reparar:
            _p(base, f"Verificando a malha de {arq.name} ({i}/{N})")
            tri, info = fechar_buracos(tri)
            if info["buracos"]:
                avisos.append(
                    f"{arq.name}: a malha tinha {info['buracos']} buraco(s) "
                    f"({info['arestas_borda']} arestas abertas); foram fechados automaticamente.")
                print(f"[reparo] {arq.name}: {info['buracos']} buraco(s) fechado(s)")

        msg = f"Fatiando {arq.name} ({i}/{N})"
        _p(base + faixa * 0.10, msg)
        volume, abertas = fatiar_volume(
            tri, shape, spacing, origem, eixo_i,
            progresso=lambda f: _p(base + faixa * (0.10 + 0.75 * f), msg))
        del tri
        if abertas:
            ks = sorted(abertas)
            avisos.append(
                f"{arq.name}: {len(ks)} fatia(s) ainda com contorno aberto (ex.: "
                f"{', '.join(str(k + 1) for k in ks[:5])}); o preenchimento pode ter falhas nelas.")

        _p(base + faixa * 0.85, f"Salvando o volume de {arq.name}…")
        destino = pasta / f"{arq.stem}.{formato}"
        if destino in gerados:  # dois STL com o mesmo nome
            destino = pasta / f"{arq.stem}_{i}.{formato}"
        salvar_volume(volume, destino, formato, spacing, origem)
        gerados.append(destino)
        preenchidos.append(int(volume.sum()))
        _p(base + faixa, f"{arq.name} concluído")
        print(f"[ok] {arq.name} -> {destino}  (voxels preenchidos: {preenchidos[-1]})")
        if dir_previa is not None:
            Path(dir_previa).mkdir(parents=True, exist_ok=True)
            np.save(Path(dir_previa) / f"vol_{i - 1}.npy", volume)
        del volume

    resumo = {
        "eixo": eixo.lower(),
        "n_fatias": int(shape[eixo_i]),
        "espacamento": float(spacing[eixo_i]),
        "grade": [int(x) for x in shape],
        "voxel_mm": [float(x) for x in spacing],
        "origem": [float(x) for x in origem],
        "voxels_preenchidos": preenchidos,
        "avisos": avisos,
    }
    return gerados, resumo


def fatiar_stl(arquivos, formato="nii", espacamento=None, n_fatias=None,
               eixo="z", pixel=None, saida=".", reparar=True):
    """Versão simples: devolve apenas a lista de caminhos gerados."""
    return fatiar_stl_detalhado(arquivos, formato, espacamento, n_fatias,
                                eixo, pixel, saida, reparar=reparar)[0]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Slicing 3D de 1 ou 2 STLs para .nii ou .nrrd")
    p.add_argument("arquivos", nargs="+", help="1 ou 2 arquivos .stl")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--espacamento", type=float, help="espaçamento entre fatias (mm)")
    g.add_argument("--n-fatias", type=int, help="número de fatias")
    p.add_argument("--formato", choices=["nii", "nrrd"], default="nii",
                   help="formato de saída (padrão: nii)")
    p.add_argument("--eixo", choices=["x", "y", "z"], default="z",
                   help="eixo de empilhamento das fatias (padrão: z)")
    p.add_argument("--pixel", type=float, default=None,
                   help="tamanho do pixel no plano da fatia, mm (padrão: = espaçamento)")
    p.add_argument("--saida", default=".", help="pasta de saída (padrão: atual)")
    p.add_argument("--sem-reparo", action="store_true",
                   help="não fecha buracos da malha antes de fatiar")
    a = p.parse_args()
    try:
        fatiar_stl(a.arquivos, a.formato, a.espacamento, a.n_fatias,
                   a.eixo, a.pixel, a.saida, reparar=not a.sem_reparo)
    except Exception as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
