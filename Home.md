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

## DataSet creation from above articles that were downloaded

```
#################################################################################################
# 01. DATASET CREATION

# The aim of this script is to create a dataset with the following information:
#   - Name of the article
#   - Content of the article
#   - Category of the article
#################################################################################################

# Installs
install.packages("readtext", dependencies=T)

# Imports
library(readtext)


# Cleaning environment data
rm(list = ls())

# Working directory
setwd('C:/Users/mohan/Desktop/UNT_Documents/Fall2021/FeatureEngineering/ICE-1/Latest-News-Classifier-master/Latest-News-Classifier-master/0. Latest News Classifier/01. Dataset Creation')

# Path definition of the news archives
path <- 'C:/Users/mohan/Desktop/UNT_Documents/Fall2021/FeatureEngineering/ICE-1/Latest-News-Classifier-master/Latest-News-Classifier-master/0. Latest News Classifier/DataCollection_Autonomous'

# List with the 5 categories
list_categories <- list.files(path=path)

# Save to dataset the number of files in each category folder
summary_categories <- data.frame(matrix(ncol = 2, nrow = 0))
colnames(summary_categories) <- c('Category', 'Number_of_Files')

for (category in list_categories){
  category_path <- paste(path, category, sep='/')
  n_files <- length(list.files(path=category_path))
  
  summary_categories = rbind(summary_categories, data.frame('Category'=category, 'Number_of_Files'=n_files))
}

summary_categories

# Read every folder and create the final dataframe
df_final <- data.frame(matrix(ncol = 3, nrow = 0))
colnames(df_final) <- c('doc_id', 'text', 'category')

for(category in list_categories){
  category_path <- paste(path, category, sep='/')

  df <- readtext(category_path)
  df["category"] = category
  
  df_final = rbind(df_final, df)
}

colnames(df_final) <- c('File_Name', 'Content', 'Category')

df_final <-
  df_final %>% 
  mutate(Complete_Filename = paste(File_Name, Category, sep='-'))

# Save dataset: .rda
save(df_final, file='Dataset.rda')

# Load dataset
load(file='Dataset.rda')

# Write csv to import to python
write.csv2(df_final,fileEncoding = 'utf8', "Autonomous_cars_dataset.csv", row.names = FALSE)



```
