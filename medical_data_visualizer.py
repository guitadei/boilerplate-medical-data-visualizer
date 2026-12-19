
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Importar os dados
df = pd.read_csv('medical_examination.csv')

# 2. Criar a coluna overweight
bmi = df['weight'] / (df['height'] / 100) ** 2
df['overweight'] = (bmi > 25).astype(int)

# 3. Normalizar cholesterol e gluc
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)


# 4. Criar gráfico categórico
def draw_cat_plot():

    # 5. Transformar os dados para formato longo
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=[
            'cholesterol', 'gluc', 'smoke',
            'alco', 'active', 'overweight'
        ]
    )

    # 6. Agrupar e contar os valores
    df_cat = df_cat.groupby(
        ['cardio', 'variable', 'value']
    ).size().reset_index(name='total')


    # 8. Criar o gráfico
    fig = sns.catplot(
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        data=df_cat,
        kind='bar'
    ).fig

    # 9. Salvar e retornar
    fig.savefig('catplot.png')
    return fig


# 10. Criar mapa de calor
def draw_heat_map():

    # 11. Limpar os dados
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Calcular a correlação
    corr = df_heat.corr()

    # 13. Criar máscara para o triângulo superior
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14. Criar a figura
    fig, ax = plt.subplots(figsize=(12, 12))

    # 15. Criar o mapa de calor
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.1f',
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.5},
        ax=ax
    )

    # 16. Salvar e retornar
    fig.savefig('heatmap.png')
    return fig
