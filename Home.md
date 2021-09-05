# ICE-1 Feature Engineering

## Import Libraries

 ```
  from search_engine_parser import GoogleSearch
  from googlesearch import search
  import newspaper
  from newspaper import Article

  import nltk
  nltk.download('punkt')
  !pip install nest_asyncio
  import nest_asyncio
  nest_asyncio.apply()

```

## Functions to retrieve articles via google API , download and save each article to an individual file

```
   def google(query):
     gresults = search(query,1000)
     return gresults

   def download_Articles(count,query,results):
     for result in results:
        try:
            count+=1
            article = Article(result)
            article.download()
            article.parse()
            article.nlp()
            file1=open(query+ str(count) + ".txt", "w")
            file1.write(str(article.text.encode('utf-8')))
            file1.close()
        except:
            continue
```

## Call above functions to retrieve articles based on keywords

```
results=google('Autonomous Cars')
download_Articles(x,"Autonomous Cars/",results)
results=google('Chocolate')
download_Articles(x,"Others/",results)

```