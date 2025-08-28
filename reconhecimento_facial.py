# -*- coding: utf-8 -*-

import cv2
import os
import pandas as pd
from deepface import DeepFace
import time
import threading
import queue

# --- CONFIGURAÇÕES E AJUSTES FINOS ---
DB_PATH = "database_faces"
DETECTOR_BACKEND = "opencv"
DISTANCE_METRIC = "cosine"

# Limiar para considerar um rosto como conhecido
SIMILARITY_THRESHOLD = 0.7 
# Limiar para o autoaperfeiçoamento. Se a distância for menor que isso, atualiza o embedding.
AUTO_UPDATE_THRESHOLD = 0.4 
# Processar 1 quadro a cada N quadros
PROCESSAR_A_CADA_FRAMES = 30 


def carregar_banco_de_dados():
    # (Esta função permanece a mesma da versão anterior)
    print("Iniciando pré-carregamento do banco de dados de rostos...")
    dados_rostos = []
    imagens_db = [f for f in os.listdir(DB_PATH) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not imagens_db:
        print(f"AVISO: Nenhuma imagem encontrada na pasta '{DB_PATH}'.")
        return []

    for nome_arquivo in imagens_db:
        caminho_imagem = os.path.join(DB_PATH, nome_arquivo)
        try:
            embedding = DeepFace.represent(img_path=caminho_imagem, model_name='VGG-Face', detector_backend=DETECTOR_BACKEND)[0]["embedding"]
            nome_pessoa = os.path.splitext(nome_arquivo)[0]
            dados_rostos.append({"nome": nome_pessoa, "embedding": embedding})
            print(f" -> Rosto de '{nome_pessoa}' carregado.")
        except Exception as e:
            print(f"AVISO: Não foi possível processar {caminho_imagem}. Erro: {e}")
            
    print(f"Pré-carregamento concluído! {len(dados_rostos)} rostos carregados na memória.")
    return dados_rostos


def encontrar_rosto_correspondente(embedding_rosto, banco_de_dados, metrica_distancia):
    # (Esta função permanece a mesma da versão anterior)
    nome_correspondente = "Desconhecido"
    melhor_distancia = float('inf')

    for dados_rosto in banco_de_dados:
        resultado = DeepFace.verify(img1_path=embedding_rosto, img2_path=dados_rosto["embedding"], model_name='VGG-Face', distance_metric=metrica_distancia, detector_backend='skip')
        distancia = resultado["distance"]
        if distancia < melhor_distancia:
            melhor_distancia = distancia
            if distancia < SIMILARITY_THRESHOLD:
                nome_correspondente = dados_rosto["nome"]

    return nome_correspondente, melhor_distancia


# --- CLASSE PARA A THREAD DA CÂMERA ---
class CameraThread(threading.Thread):
    def __init__(self, frame_queue):
        super().__init__()
        self.frame_queue = frame_queue
        self.cap = cv2.VideoCapture(0)
        self.running = True

    def run(self):
        print("Thread da câmera iniciada.")
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Mostra a visualização fluida e ininterrupta
            cv2.imshow("Camera ao Vivo (Fluida)", frame)
            
            # Coloca o frame na fila para ser processado pela outra thread
            if not self.frame_queue.full():
                self.frame_queue.put(frame)

            # A tecla 'q' nesta janela também fecha o programa
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
        
        self.cap.release()
        print("Thread da câmera finalizada.")


def main():
    banco_de_dados_carregado = carregar_banco_de_dados()
    if not banco_de_dados_carregado:
        return
    
    # Fila para comunicação entre as threads. Tamanho 1 para sempre pegar o frame mais recente.
    frame_queue = queue.Queue(maxsize=1)
    
    # Inicia a thread da câmera
    camera_thread = CameraThread(frame_queue)
    camera_thread.daemon = True # Permite que o programa principal feche a thread
    camera_thread.start()

    print("Thread de reconhecimento iniciada. Pressione 'q' em qualquer janela para sair.")
    
    frame_count = 0
    ultimo_resultado = {}

    while camera_thread.running:
        try:
            # Pega o frame mais recente da fila
            frame = frame_queue.get(timeout=1)
            frame_analise = frame.copy() # Cria uma cópia para desenhar
            frame_count += 1
            
            if frame_count % PROCESSAR_A_CADA_FRAMES == 0:
                ultimo_resultado = {}
                try:
                    rostos_detectados = DeepFace.extract_faces(img_path=frame_analise, detector_backend=DETECTOR_BACKEND, enforce_detection=False, align=True)
                    
                    for i, rosto_info in enumerate(rostos_detectados):
                        box = rosto_info['facial_area']
                        x, y, w, h = box['x'], box['y'], box['w'], box['h']
                        rosto_recortado = frame_analise[y:y+h, x:x+w]
                        
                        embedding_novo = DeepFace.represent(img_path=rosto_recortado, model_name='VGG-Face', enforce_detection=False, detector_backend='skip')[0]["embedding"]
                        nome, distancia = encontrar_rosto_correspondente(embedding_novo, banco_de_dados_carregado, DISTANCE_METRIC)
                        
                        # --- LÓGICA DE AUTOAPERFEIÇOAMENTO ---
                        if nome != "Desconhecido" and distancia < AUTO_UPDATE_THRESHOLD:
                            # Encontra a pessoa no banco de dados e atualiza o embedding
                            for pessoa in banco_de_dados_carregado:
                                if pessoa["nome"] == nome:
                                    print(f"✨ Autoaperfeiçoamento: Atualizando embedding para '{nome}' com uma imagem melhor (distância: {distancia:.2f})")
                                    pessoa["embedding"] = embedding_novo
                                    break # Para a busca
                        
                        ultimo_resultado[i] = {"nome": nome, "distancia": distancia, "box": (x, y, w, h)}

                except Exception as e:
                    pass

            for i, res in ultimo_resultado.items():
                x, y, w, h = res["box"]
                nome, distancia = res["nome"], res["distancia"]
                cor = (0, 0, 255) if nome == "Desconhecido" else (0, 255, 0)
                cv2.rectangle(frame_analise, (x, y), (x + w, y + h), cor, 2)
                texto = f"{nome} ({distancia:.2f})"
                cv2.putText(frame_analise, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)

            cv2.imshow("Analise de Reconhecimento", frame_analise)

        except queue.Empty:
            # Se a fila estiver vazia, apenas continua
            continue

        if cv2.waitKey(1) & 0xFF == ord('q'):
            camera_thread.running = False # Sinaliza para a outra thread parar

    # Garante que a thread da câmera termine
    camera_thread.running = False
    camera_thread.join()
    cv2.destroyAllWindows()
    print("Programa finalizado.")


if __name__ == "__main__":
    main()