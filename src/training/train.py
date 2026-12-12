import json
import time
import torch
import torch.nn as nn
import torch.optim as optim


def train_one_run(
    model_type,
    seed,
    build_model,
    train_loader,
    validation_loader,
    device,
    num_classes,
    learning_rate,
    epochs,
    checkpoint_output_dir,
    results_dir,
    set_seed
):
    print("\n" + "=" * 55)
    print(f"STARTING: {model_type} | SEED: {seed}")
    print("=" * 55)

    set_seed(seed)

    if train_loader.generator is not None:
        train_loader.generator.manual_seed(seed)

    model = build_model(
        model_type=model_type,
        pretrained=True,
        num_classes=num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    checkpoint_output_dir = Path(checkpoint_output_dir)
    results_dir = Path(results_dir)

    checkpoint_output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = -1.0
    best_epoch = 0
    history = []

    checkpoint_path = (
        checkpoint_output_dir /
        f"{model_type}_seed{seed}_best.pth"
    )

    history_path = (
        results_dir /
        f"{model_type}_seed{seed}_history.json"
    )

    run_start = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0
        total_batches = len(train_loader)

        print(f"\nEpoch {epoch + 1}/{epochs} started.", flush=True)

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

            if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == total_batches:
                elapsed = time.time() - epoch_start
                print(
                    f"Training batch {batch_idx + 1}/{total_batches} "
                    f"| Elapsed: {elapsed / 60:.1f} min",
                    flush=True
                )

        train_loss /= train_total
        train_accuracy = 100 * train_correct / train_total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in validation_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_accuracy = 100 * val_correct / val_total

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy
        }

        history.append(epoch_result)

        print(f"\nEpoch {epoch + 1}/{epochs} completed.")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")
        print(f"Epoch time: {(time.time() - epoch_start) / 60:.2f} minutes")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            torch.save(model.state_dict(), checkpoint_path)
            print("Best checkpoint saved.", flush=True)

        with open(history_path, "w") as file:
            json.dump(history, file, indent=4)

    print("\nRUN COMPLETED")
    print("Model:", model_type)
    print("Seed:", seed)
    print("Best epoch:", best_epoch)
    print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
    print(f"Total run time: {(time.time() - run_start) / 60:.2f} minutes")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_type,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path)
    }
