from transformers import BlipForConditionalGeneration, BlipProcessor, GPT2LMHeadModel, GPT2Tokenizer
import torch
from PIL import Image
from colorama import init, Fore, Style

init(autoreset=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"{Fore.CYAN} Loading BLIP model")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
print(f"{Fore.CYAN} Loading GPT2 model")
gpt2tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)



def generate_basic_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    out = blip_model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

def generate_text(prompt, max_length=60):
    inputs = gpt2tokenizer.encode(prompt, return_tensors="pt").to(device)
    outputs = gpt2_model.generate(inputs, max_length=max_length, num_return_sequences=1)
    text = gpt2tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text

def truncate_text(text, word_limit):
    return " ".join(text.strip().split()[:word_limit])

def print_menu():
    print("1. Caption(5 words)")
    print("2. Description(30 words)")
    print("3. Summary(50 words)")
    print(f"4.{Style.BRIGHT} Exit")




def main():
    
    image_path = input("Enter image path: ").strip()

    try:
        Image.open(image_path)
    except:
        print(f"Invalid image path")

        return
    try:
        basic_caption = generate_basic_caption(image_path)

        print(f"Basic Caption: {basic_caption}")

    except Exception as e:
        print(f"Failed to generate caption: {e}")
        return
    
    while True:
        print_menu()
        choice = input("Select an option (1-4): ").strip()
        if choice == "1":
            print(f"Caption: {truncate_text(basic_caption, 5)}\n")
        elif choice == "2":
            prompt = f"Expand this caption into a 30 word description: {basic_caption}"
            try:
                description = generate_text(prompt, max_length=80)
                print(f"Description: {truncate_text(description, 30)}\n")
            except Exception as e:
                print(f"Failed to generate caption: {e}")
        elif choice == "3":
            prompt = f"Expand this caption into a 50 word description: {basic_caption}"
            try:
                summary = generate_text(prompt, max_length=100)
                print(f"Summary: {truncate_text(summary, 50)}\n")
            except Exception as e:
                print(f"Failed to generate caption: {e}")
        elif choice == "4":
            print("Good bye!")
            break
        else:
            print("Enter a number 1 to 4")

if __name__ == "__main__":
    main()
