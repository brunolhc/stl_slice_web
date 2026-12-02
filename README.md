# STL Slicer

Fatia 1 ou 2 arquivos STL juntos (mesma grade 3D) e devolve um volume `.nii` ou `.nrrd`
por STL enviado.

## Estrutura
```
app.py              interface web (Flask)
stl_slicer.py       núcleo de fatiamento (também funciona via linha de comando)
templates/index.html
requirements.txt  Dockerfile  render.yaml  .dockerignore
```

## Rodar localmente (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
# abra http://localhost:5000
```

## Deploy no Render
1. Suba esta pasta para um repositório no GitHub.
2. No Render: **New → Blueprint** e escolha o repositório (ele lê o `render.yaml`).
   Ou **New → Web Service → Docker** e configure o *Health Check Path* como `/healthz`.
3. Aguarde o build e abra a URL gerada.

## Variáveis de ambiente
| Variável        | Padrão     | Função                                          |
|-----------------|------------|-------------------------------------------------|
| `MAX_UPLOAD_MB` | 50         | tamanho máximo do upload                        |
| `MAX_VOXELS`    | 60000000   | limite total de voxels (todos os volumes)       |
| `JOB_TTL_MIN`   | 60         | minutos até apagar os resultados do servidor    |

## Barra de progresso
O fatiamento roda em segundo plano (`POST /fatiar` devolve um `job_id`) e a página consulta
`GET /status/<job_id>` a cada ~0,7 s. A barra mostra o upload e depois o andamento por fatia.
O estado dos jobs fica em memória, então **mantenha `--workers 1`** no gunicorn (já é o padrão
do `Dockerfile`). Só um fatiamento roda por vez; os demais aguardam na fila.

## Observações do plano free
- 512 MB de RAM: se aparecer erro de memória, reduza `MAX_VOXELS`.
- O serviço "dorme" quando ocioso e o disco é efêmero (resultados somem em reinícios).
