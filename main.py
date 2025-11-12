

from transformers import (
    CLIPProcessor, CLIPModel,
    BlipProcessor, BlipForConditionalGeneration,
    BlipForQuestionAnswering
)
from langchain_google_genai import ChatGoogleGenerativeAI
from chromadb import Client
from chromadb.config import Settings
from PIL import Image
import torch
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")


print(" Loading Models...")


clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()


blip_caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
blip_caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")


blip_vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
blip_vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)


client = Client(Settings(persist_directory="./chroma_store"))
collection = client.get_or_create_collection("image_collection")


def get_image_embedding(image_path):
    """Get normalized CLIP embedding vector for an image."""
    image = Image.open(image_path)
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_embeds = clip_model.get_image_features(**inputs)
    image_embeds /= image_embeds.norm(p=2, dim=-1, keepdim=True)
    return image_embeds[0].tolist()


def generate_caption(image_path):
    """Generate a descriptive caption using BLIP."""
    image = Image.open(image_path)
    inputs = blip_caption_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        out = blip_caption_model.generate(**inputs)
    caption = blip_caption_processor.decode(out[0], skip_special_tokens=True)
    return caption


def answer_image_question(image_path, question):
    """Answer a specific question about an image using BLIP-VQA."""
    image = Image.open(image_path)
    inputs = blip_vqa_processor(images=image, text=question, return_tensors="pt")
    with torch.no_grad():
        out = blip_vqa_model.generate(**inputs)
    answer = blip_vqa_processor.decode(out[0], skip_special_tokens=True)
    return answer



def add_image_to_db(image_path):
    caption = generate_caption(image_path)
    embedding = get_image_embedding(image_path)

    existing = collection.get(ids=[image_path])
    if existing and len(existing["ids"]) > 0:
        print(f" '{image_path}' already exists. Skipping.")
        return

    collection.add(
        ids=[image_path],
        embeddings=[embedding],
        metadatas=[{"caption": caption, "path": image_path}],
    )
    print(f" Added {image_path}")
    print(f" Caption: {caption}")



def query_image(question):
    """Find relevant image using CLIP, answer with BLIP-VQA, and reason using Gemini."""
    
    inputs = clip_processor(text=question, return_tensors="pt")
    with torch.no_grad():
        text_embeds = clip_model.get_text_features(**inputs)
    text_embeds /= text_embeds.norm(p=2, dim=-1, keepdim=True)

    
    results = collection.query(query_embeddings=[text_embeds[0].tolist()], n_results=1)
    if not results["ids"]:
        print(" No matching images found.")
        return

    image_path = results["ids"][0][0]
    metadata = results["metadatas"][0][0]
    caption = metadata["caption"]

    print(f"\n Closest Match: {image_path}")
    print(f"Caption: {caption}")

   
    visual_answer = answer_image_question(image_path, question)
    print(f" Visual Answer (BLIP): {visual_answer}")

   
    prompt = f"""
You are an expert assistant combining vision and reasoning.

Image Path: {image_path}
Image Caption: {caption}
Visual Model Answer: {visual_answer}

User Question: "{question}"

Refine and expand the visual model’s answer into a complete natural response.
If the visual answer is vague, infer logically from the caption and context.
"""

    response = llm.invoke(prompt)
    print("\n Gemini Final Answer:")
    print(response.content)



if __name__ == "__main__":
    print("===Multimodal Image Q&A System ===")
    add_image_to_db("apple.jpg")
    add_image_to_db("fr.jpg")
    add_image_to_db("answer.png")

    print(f"\nDB now contains: {collection.count()} entries")

    while True:
        q = input("\nAsk a question (or 'exit'): ")
        if q.lower() == "exit":
            break
        query_image(q)


