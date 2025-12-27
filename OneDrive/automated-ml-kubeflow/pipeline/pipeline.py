from kfp import dsl

@dsl.component(base_image="python:3.9")
def preprocess():
    print("Data preprocessing completed")

@dsl.component(base_image="python:3.9")
def train():
    print("Model training completed")

@dsl.component(base_image="python:3.9")
def evaluate():
    print("Model evaluation completed")

@dsl.component(base_image="python:3.9")
def deploy():
    print("Model deployed successfully")

@dsl.pipeline(name="automated-ml-cicd-pipeline")
def ml_pipeline():
    p = preprocess()
    t = train().after(p)
    e = evaluate().after(t)
    deploy().after(e)
