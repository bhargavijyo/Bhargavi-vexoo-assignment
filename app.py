import os
import sys

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main_menu():
    while True:
        clear_screen()
        print("="*60)
        print(" Vexoo Labs - AI Engineer Assignment Runner ")
        print("="*60)
        print("1. Run Part 1: Document Ingestion & Knowledge Pyramid")
        print("2. Run Part 2: GSM8K Reasoning Model Training")
        print("3. Run Bonus: Reasoning-Aware Adapter Simulation")
        print("4. View Summary Report")
        print("5. Exit")
        print("-"*60)
        
        choice = input("Select an option (1-5): ")
        
        if choice == '1':
            print("\n[*] Starting Part 1: Ingestion System...")
            os.system("python part_1_ingestion/ingestion_system.py")
            input("\nPress Enter to return to menu...")
        elif choice == '2':
            print("\n[*] Starting Part 2: GSM8K Training...")
            print("[NOTE] This script requires significant hardware/auth.")
            os.system("python part_2_reasoning/train_gsm8k.py")
            input("\nPress Enter to return to menu...")
        elif choice == '3':
            print("\n[*] Starting Bonus: Reasoning Adapter Simulation...")
            os.system("python bonus_reasoning_adapter/reasoning_adapter.py")
            input("\nPress Enter to return to menu...")
        elif choice == '4':
            clear_screen()
            print("--- Summary Report ---\n")
            try:
                with open("summary_report.md", "r") as f:
                    print(f.read())
            except FileNotFoundError:
                print("[!] Error: summary_report.md not found.")
            input("\nPress Enter to return to menu...")
        elif choice == '5':
            print("\nExiting. Good luck with the assignment!")
            break
        else:
            print("\n[!] Invalid choice. Please try again.")
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    main_menu()
