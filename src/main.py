import os
import xarray as xr
import matplotlib.pyplot as plt

# Descobre automaticamente a pasta raiz do projeto a partir de src/
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

data_dir = os.path.join(PROJECT_DIR, "data")
nc_path = os.path.join(data_dir, "sst.mnmean.nc")

if not os.path.exists(nc_path):
    print(f"\n[ERRO CRÍTICO] O ficheiro 'sst.mnmean.nc' não foi encontrado na pasta data/!")
    exit()

# Garantir que as pastas das classes existem
classes = ['el-nino', 'la-nina', 'neutro']
for c in classes:
    os.makedirs(os.path.join(data_dir, c), exist_ok=True)

print("A carregar o dataset local com xarray...")
ds = xr.open_dataset(nc_path)
sst = ds['sst']

# Definir anos de referência para cada classe
amostras_por_classe = {
    'el-nino': [1982, 1987, 1997, 2015, 2023], 
    'la-nina': [1988, 1999, 2007, 2020, 2021],
    'neutro':  [1993, 2001, 2013, 2014, 2018]
}

def gerar_imagens_classe(nome_classe, lista_anos):
    print(f"\nA gerar imagens focadas na América do Sul para a classe: {nome_classe}...")
    contador = 0
    
    for ano in lista_anos:
        for mes_idx in [1, 4, 7, 10]: # 4 meses por ano
            if contador >= 30: # Meta de 30 imagens por classe
                break
                
            data_str = f"{ano}-{mes_idx:02d}-01"
            try:
                # Seleciona o mês mais próximo
                subset = sst.sel(time=data_str, method='nearest')
                
                # Recorte geográfico específico para a América do Sul e oceanos vizinhos
                # Lat: 15 (Norte) até -55 (Sul) | Lon: 270 a 330 (Oeste a Leste do continente)
                regiao_sa = subset.sel(lat=slice(15, -55), lon=slice(270, 330))
                
                fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
                regiao_sa.plot(ax=ax, cmap='coolwarm', add_colorbar=False)
                
                # Deixar a imagem 100% limpa para PDI (sem títulos, eixos ou margens)
                ax.set_title('')
                ax.axis('off')
                
                caminho_arquivo = os.path.join(data_dir, nome_classe, f"amostra_{contador+1:02d}.png")
                plt.savefig(caminho_arquivo, bbox_inches='tight', pad_inches=0)
                plt.close(fig)
                
                contador += 1
                print(f"[{nome_classe}] Guardado: amostra_{contador:02d}.png")
                
            except Exception as e:
                print(f"Erro ao processar {data_str}: {e}")

# Executar o ciclo para todas as classes
for classe, anos in amostras_por_classe.items():
    anos_expandidos = anos * 6 
    gerar_imagens_classe(classe, anos_expandidos)

print("\nProcesso concluído com sucesso! Todas as imagens focadas na América do Sul estão guardadas nas pastas data/.")