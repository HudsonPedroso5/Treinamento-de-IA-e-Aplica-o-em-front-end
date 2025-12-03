import pandas as pd
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS # Necessário para comunicação entre o site (Frontend) e o servidor (Backend)

# =============================================================================
# 1. Configurar o Flask (Servidor Web)
# =============================================================================
app = Flask(__name__)
# Habilita o CORS para permitir que o seu site (index.html) acesse esta API
CORS(app) 

# Nome do arquivo do seu modelo.
# AGORA O NOME ESTÁ CORRETO: TreinamentoRandoForest1.pkcls
MODEL_FILE_NAME = 'modelo_pipeline_final.pkl'

# =============================================================================
# 2. Carregar o Modelo/Pipeline Treinado
# =============================================================================
try:
    # O joblib carrega o pipeline completo que contém o pré-processador e o modelo
    model = joblib.load(MODEL_FILE_NAME)
    print(f"✅ Modelo de IA carregado com sucesso: {MODEL_FILE_NAME}")
except FileNotFoundError:
    model = None
    print(f"❌ ERRO: Arquivo do modelo '{MODEL_FILE_NAME}' não encontrado.")
    print("Verifique se o arquivo está na mesma pasta do 'app.py' e se o nome está exato.")
except Exception as e:
    model = None
    print(f"❌ ERRO ao carregar o modelo: {e}")

# =============================================================================
# 3. Definir o Endpoint de Previsão
# =============================================================================
@app.route('/predict', methods=['POST'])
def predict():
    # Verifica se o modelo foi carregado corretamente
    if model is None:
        return jsonify({'error': 'Modelo de IA não está disponível.'}), 503
    
    # Receber dados JSON do frontend (index.html)
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({'error': 'Formato de dados JSON inválido.'}), 400
    
    # As colunas devem estar na mesma ordem e com o mesmo nome do treinamento
    # Esta ordem deve replicar a ordem de features que o seu pipeline do Orange/Scikit-learn espera.
    features_order = [
        'Education', 'JoiningYear', 'City', 'PaymentTier', 'Age',
        'Gender', 'EverBenched', 'ExperienceInCurrentDomain'
    ]
    
    # Criar um DataFrame a partir dos dados recebidos
    try:
        # Nota: O Orange/Scikit-learn espera as colunas na mesma ordem do treinamento!
        input_df = pd.DataFrame([data], columns=features_order)
    except Exception as e:
        return jsonify({'error': f'Erro na formatação dos dados de entrada: {e}'}), 400

    # Fazer a Previsão (o pipeline aplica o pré-processamento e classifica)
    try:
        # O modelo já carregado é o seu pipeline completo.
        prediction_proba = model.predict_proba(input_df)[0]
        predicted_class = model.predict(input_df)[0]
        
        # 4. Retornar o resultado para o site
        return jsonify({
            'prediction': int(predicted_class),
            # Probabilidade de Saída (LeaveOrNot = 1)
            'probability_leave': round(prediction_proba[1] * 100, 2), 
            # Probabilidade de Permanência (LeaveOrNot = 0)
            'probability_stay': round(prediction_proba[0] * 100, 2)    
        })
    except Exception as e:
        # Erro durante a previsão. Pode ser erro de pré-processamento (colunas/tipos).
        return jsonify({'error': f'Erro durante a previsão do modelo. Detalhe: {e}'}), 500


# =============================================================================
# 4. Rodar o Servidor
# =============================================================================
if __name__ == '__main__':
    # Para iniciar, salve este arquivo e execute 'python app.py' no terminal
    app.run(port=5000, debug=True)