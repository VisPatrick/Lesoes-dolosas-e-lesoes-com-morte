import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

ENDERECO_DADOS = 'https://www.ispdados.rj.gov.br/Arquivos/BaseDPEvolucaoMensalCisp.csv'

#  Obtebdondo os dados
try:
    print("Baixando os dados...")
    df_ocorrencias = pd.read_csv(ENDERECO_DADOS, sep=';', encoding='iso-8859-1')

    # print(df_ocorrencias.head(10))
except Exception as e:
    print(f"Erro ao baixar os dados: {e}")
    exit()

#   Delimitando as Variáveis e totalizando
try:
    df_ocorrencias = df_ocorrencias[['cisp', 'lesao_corp_dolosa', 'lesao_corp_morte']]

#   Totalizando os dados
    df_total_ocorrencia = df_ocorrencias.groupby(['cisp']).sum(['lesao_corp_dolosa', 'lesao_corp_morte']).reset_index()
    print(df_total_ocorrencia.head())

except Exception as e:
    print(f"Erro ao delimitar as variáveis: {e}")
    exit()

#   Caculando correlação 
try:
    df_total_ocorrencia_correlacao = (
        df_total_ocorrencia[
            df_total_ocorrencia['lesao_corp_dolosa'] < np.
            percentile(df_total_ocorrencia['lesao_corp_dolosa'], 95)
        ]
     )
    df_total_ocorrencias_correlacao = (
        df_total_ocorrencia_correlacao[
            df_total_ocorrencia_correlacao['lesao_corp_morte'] < np.
            percentile(df_total_ocorrencia_correlacao['lesao_corp_morte'], 99)
        ]
     )
    correlacao = df_total_ocorrencias_correlacao.corr()
    print(correlacao)

#   Arrays
    array_ocorrencias_lesao = np.array(df_total_ocorrencias_correlacao['lesao_corp_dolosa'])
    array_ocorrencias_morte = np.array(df_total_ocorrencias_correlacao['lesao_corp_morte'])

#   Calculando correlação
    correlacao = np.corrcoef(array_ocorrencias_lesao, array_ocorrencias_morte)[0, 1]
    print(f"\nCorrelação: {correlacao}")

except Exception as e:
    print(f"Erro ao calcular correlação: {e}")
    exit()

# Aplicando Modelo de regressão linerar
try:
    print('\nIniciando regressão linear...')
    print(30*'=')
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        array_ocorrencias_lesao,
        array_ocorrencias_morte,
        test_size=0.2,
        random_state=42
    )
#   Normalizando os dados
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, 1))
    X_test = scaler.transform(X_test.reshape(-1, 1))

#   Treinando o modelo
    from sklearn.linear_model import LinearRegression
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)  # Treinando

    r2_score = modelo.score(X_test, y_test)  # Avaliando
    print(f"R² score: {r2_score:.2f}")
    print(f"Coefficiente angular: {modelo.coef_[0]:.2f}")
    print(f"Coefficiente linear: {modelo.intercept_:.2f}")
except Exception as e:
    print(f"Erro ao aplicar modelo de regressão linear: {e}")
    exit()

#   Previsão
try:
    print('\nPrevisão...')
    array_dolosa_pred = np.array([40000, 50000, 60000])
    array_dolosa_pred = scaler.transform(array_dolosa_pred.reshape(-1, 1))
    array_morte_pred = modelo.predict(array_dolosa_pred)
    print(f'Lesões com morte: {array_morte_pred}')
except Exception as e:
    print(f"Erro ao prever os dados: {e}")
    exit()


try:
    print('Avaliando o modelo de previsões...')

    plt.subplots(2, 2, figsize=(15, 5))
    plt.suptitle('Avaliação do modelo de regressão')


    # POSIÇÃO 1: Gráfico de Dispersão entre os arrays
    plt.subplot(2, 2, 1)

    sns.regplot(x=array_ocorrencias_lesao, y=array_ocorrencias_morte)
    plt.title('Gráfico de dispersão')
    plt.xlabel('Lesões Dolosas')
    plt.ylabel('Lesões com MorteS')

    # Posicionar o texto no início do gráfico
    plt.text(min(array_ocorrencias_lesao),
             max(array_ocorrencias_morte),
             f'Correlação: {correlacao}',
             fontsize=10)


    # POSIÇÃO 2: Gráfico de dispersão entre os dados reais e previsto
    plt.subplot(2, 2, 2)

    # Testar o modelo preditivo nos dados de X_teste
    # Saída na escal original dos dados
    y_pred = modelo.predict(X_test)

    # Retornar os dados de teste para escala real
    X_test = scaler.inverse_transform(X_test)

    # Gráfico de dispersão sem a linha de regressão
    plt.scatter(X_test, y_test, color='blue', label='Dados reais')
    plt.scatter(X_test, y_pred, color='red', label='Previsões')

    plt.title('Dados reais x previstos')
    plt.xlabel('Lesões dolosas')
    plt.ylabel('Lesões com morte')

    plt.legend()


    # POSIÇÃO 3: Resíduos
    plt.subplot(2, 2, 3)

    residuos = y_test - y_pred

    # plotar em gráfico de dispersão
    plt.scatter(y_pred, residuos)

    # adicioanar uma linha constante no 0
    plt.axhline(y=0, color='black', linewidth=2)

    plt.title('Resíduos')
    plt.xlabel('Previsões')
    plt.ylabel('Resíduos')


    #   POSIÇÃO 4: Dispersão dos valores simulados
    plt.subplot(2, 2, 4)

    plt.scatter(array_dolosa_pred, array_morte_pred)

    plt.title('Recuperações de veículos simuladas')
    plt.xlabel('Lesões dolosas')
    plt.ylabel('Lesões com morte')

    plt.tight_layout()
    plt.show()

except ImportError as e:
    print("Erro ao avaliar o modelo: ", e)
    exit()