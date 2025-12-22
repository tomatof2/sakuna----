import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd

#导入数据
xlsx_file = "data_raw/akua 歌  2023.08.28.xlsx"
df = pd.read_excel(xlsx_file)


#改名改标签删空列
df = df.dropna()
df=df.drop(columns=["网易云电台 （オーディオ）","歌手/制作人 （アーティスト）","简介 （说明）","直播存档 （URL）","备注（メモ）"])
df=df.rename(columns={"歌名": "title", "配信日期（GMT+8）": "stream_date","译名/英名 （翻訳名）":"translated_title","原直播标题 （タイトル）":"stream_title"})

#添加ID列
df["stream_id"] = pd.factorize(df["stream_date"].fillna(""))[0]
df["song_id"] = df.groupby("translated_title").ngroup() + 1


df.to_csv("data_processed/third.csv", index=False, encoding='utf-8-sig')