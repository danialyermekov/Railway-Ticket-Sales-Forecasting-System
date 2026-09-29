import pandas as pd
import numpy as np
from typing import Union, Sequence, Any
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]
def get_error_analysis_df(test_df: pd.DataFrame, y_test: ArrayLike, preds: ArrayLike) -> pd.DataFrame:
    """
    Генерирует датафрейм для детального анализа ошибок модели.
    
    Параметры:
    - test_df: Тестовый датафрейм ДО кодирования категорий (содержит имена станций и PZD).
    - y_test: Фактические значения целевой переменной.
    - preds: Предсказанные значения.
    """
    # 1. Собираем DataFrame. Используем .values, чтобы избежать конфликтов индексов
    errors_df = pd.DataFrame({
        'date': test_df.index, 
        'stanotp': test_df['STANOTP_NAME'].values,
        'stannazn': test_df['STANNAZN_NAME'].values,
        'pzd': test_df['PZD'].values,
        'fact': np.array(y_test).flatten(),
        'prediction': np.array(preds).flatten()
    })
    
    # 2. Округляем до целых единиц
    errors_df['prediction'] = np.maximum(0, np.round(errors_df['prediction'])).astype(int)
    errors_df['fact'] = np.round(errors_df['fact']).astype(int)
    
    # 3. Рассчитываем абсолютную ошибку
    errors_df['abs_error'] = np.abs(errors_df['fact'] - errors_df['prediction'])
    
    # 4. Рассчитываем процентную ошибку
    errors_df['perc_error'] = np.where(
        errors_df['fact'] > 0,
        errors_df['abs_error'] / errors_df['fact'],
        0.0
    )
    
    # 5. Классифицируем тип ошибки
    errors_df['error_type'] = np.where(
        errors_df['prediction'] > errors_df['fact'], 
        'Перепрогноз', 
        'Недопрогноз'
    )
    
    return errors_df.sort_values(by='abs_error', ascending=False)




def analyze_errors(df: pd.DataFrame, top_n: int = 15) -> None:
    """
    Детальный анализ ошибок модели.
    
    df должен содержать колонки:
        date, stanotp, stannazn, pzd, fact, prediction, abs_error, perc_error, error_type
    """

    fig = plt.figure(figsize=(20, 24))
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── 1. Распределение абсолютной ошибки ───────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(df['abs_error'], bins=50, color='steelblue', edgecolor='white')
    ax1.axvline(df['abs_error'].median(), color='red', linestyle='--', label=f"Медиана: {df['abs_error'].median():.1f}")
    ax1.axvline(df['abs_error'].mean(), color='orange', linestyle='--', label=f"Среднее: {df['abs_error'].mean():.1f}")
    ax1.set_title('Распределение абсолютной ошибки')
    ax1.set_xlabel('Абсолютная ошибка')
    ax1.legend()

    # ── 2. Факт vs Предсказание ───────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(df['fact'], df['prediction'], alpha=0.3, s=5, color='steelblue')
    max_val = max(df['fact'].max(), df['prediction'].max())
    ax2.plot([0, max_val], [0, max_val], 'r--', label='Идеал')
    ax2.set_title('Факт vs Предсказание')
    ax2.set_xlabel('Факт')
    ax2.set_ylabel('Предсказание')
    ax2.legend()

    # ── 3. Ошибка по бакетам таргета ─────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    bins = [0, 5, 10, 20, 50, 100, float('inf')]
    labels = ['0-5', '5-10', '10-20', '20-50', '50-100', '100+']
    df['bucket'] = pd.cut(df['fact'], bins=bins, labels=labels)
    bucket_stats = df.groupby('bucket', observed=True).agg(
        mae=('abs_error', 'mean'),
        mape=('perc_error', 'mean'),
        count=('abs_error', 'count')
    ).reset_index()
    bars = ax3.bar(bucket_stats['bucket'], bucket_stats['mae'], color='steelblue')
    ax3.bar_label(bars, labels=[f"n={v:,}" for v in bucket_stats['count']], fontsize=8, padding=3)
    ax3.set_title('MAE по диапазонам факта')
    ax3.set_xlabel('Диапазон факта')
    ax3.set_ylabel('MAE')

    # ── 4. Недопрогноз vs Перепрогноз ────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    error_counts = df['error_type'].value_counts()
    ax4.pie(error_counts, labels=error_counts.index, autopct='%1.1f%%',
            colors=['#e74c3c', '#2ecc71'], startangle=90)
    ax4.set_title('Недопрогноз vs Перепрогноз')

    # ── 5. Топ маршрутов по суммарной ошибке ─────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    df['route'] = df['stanotp'] + ' → ' + df['stannazn']
    top_routes = (
        df.groupby('route')
        .agg(
            total_error=('abs_error', 'sum'),
            mean_error=('abs_error', 'mean'),
            count=('abs_error', 'count')
        )
        .sort_values('total_error', ascending=False)
        .head(top_n)
    )

    bars = ax5.barh(
        top_routes.index[::-1],
        top_routes['total_error'].values[::-1],  # явно указываем колонку
        color='steelblue'
    )
    # Добавляем среднюю ошибку и количество как подпись
    labels = [
        f"MAE={row.mean_error:.1f}, n={row.count:,}"
        for row in top_routes[::-1].itertuples()
]
    ax5.bar_label(bars, labels=labels, fontsize=7, padding=3)
    ax5.set_title(f'Топ-{top_n} маршрутов по суммарной ошибке')
    ax5.set_xlabel('Суммарная абсолютная ошибка')

    # ── 6. Ошибка по месяцам ─────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    df['month'] = pd.to_datetime(df['date']).dt.to_period('M').astype(str)
    monthly = df.groupby('month')['abs_error'].mean().reset_index()
    ax6.plot(monthly['month'], monthly['abs_error'], marker='o', color='steelblue')
    ax6.set_title('MAE по месяцам')
    ax6.set_xlabel('Месяц')
    ax6.set_ylabel('MAE')
    ax6.tick_params(axis='x', rotation=45)

    # ── 7. Топ поездов по ошибке ──────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[3, 0])
    top_pzd = (
        df.groupby('pzd')['abs_error']
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )
    ax7.barh(top_pzd.index[::-1].astype(str), top_pzd.values[::-1], color='steelblue')
    ax7.set_title(f'Топ-{top_n} поездов по средней ошибке')
    ax7.set_xlabel('MAE')

    # ── 8. MAPE по диапазонам факта ───────────────────────────────────────────
    ax8 = fig.add_subplot(gs[3, 1])
    ax8.bar(bucket_stats['bucket'], bucket_stats['mape'], color='salmon')
    ax8.set_title('MAPE по диапазонам факта')
    ax8.set_xlabel('Диапазон факта')
    ax8.set_ylabel('MAPE')

    plt.suptitle('Анализ ошибок модели', fontsize=16, fontweight='bold', y=1.01)
    plt.savefig('error_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ── Текстовый summary ─────────────────────────────────────────────────────
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Всего предсказаний:  {len(df):,}")
    print(f"MAE:                 {df['abs_error'].mean():.3f}")
    print(f"WAPE:                {df['abs_error'].sum() / df['fact'].sum():.3f}")
    print(f"Недопрогноз:         {(df['error_type'] == 'Недопрогноз').mean():.1%}")
    print(f"Перепрогноз:         {(df['error_type'] == 'Перепрогноз').mean():.1%}")
    print(f"\nХудший маршрут:      {top_routes.index[0]}")
    print(f"Худший поезд:        {top_pzd.index[0]}")