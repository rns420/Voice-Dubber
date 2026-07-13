import { useState, useRef } from "react";
import { useLocation } from "wouter";
import { UploadCloud, FileVideo, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";

export default function Home() {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [, setLocation] = useLocation();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleUpload = async (file: File) => {
    setIsUploading(true);
    const formData = new FormData();
    formData.append("video", file);
    try {
      const res = await fetch("/api/jobs/upload", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error("Upload failed");
      const data = await res.json();
      setLocation(`/jobs/${data.id}`);
    } catch (e) {
      console.error(e);
      alert("Failed to upload video.");
    } finally {
      setIsUploading(false);
    }
  };

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const onDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("video/")) {
      handleUpload(file);
    }
  };

  const onChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleUpload(file);
    }
  };

  return (
    <div className="space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">New Dubbing Job</h1>
        <p className="text-muted-foreground mt-2">
          Upload a Hindi video to begin the AI dubbing process.
        </p>
      </div>

      <Card
        className={`border-2 border-dashed transition-all duration-200 ${
          isDragging
            ? "border-primary bg-primary/5"
            : "border-border hover:border-muted-foreground/50"
        } ${isUploading ? "opacity-50 pointer-events-none" : ""}`}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        <CardContent className="flex flex-col items-center justify-center py-24 text-center">
          {isUploading ? (
            <Loader2 className="w-12 h-12 text-primary animate-spin mb-4" />
          ) : (
            <div className="w-16 h-16 rounded-full bg-secondary flex items-center justify-center mb-6">
              <UploadCloud className="w-8 h-8 text-primary" />
            </div>
          )}
          
          <h3 className="text-xl font-semibold mb-2">
            {isUploading ? "Uploading video..." : "Drag and drop your video"}
          </h3>
          <p className="text-muted-foreground mb-6 max-w-sm">
            {isUploading
              ? "Please wait while we securely transfer your file."
              : "Supports .mp4, .mkv, .avi, and .mov formats up to 500MB."}
          </p>

          <input
            type="file"
            ref={fileInputRef}
            className="hidden"
            accept="video/*"
            onChange={onChange}
          />
          {!isUploading && (
            <Button
              size="lg"
              onClick={() => fileInputRef.current?.click()}
              className="gap-2 font-semibold"
            >
              <FileVideo className="w-5 h-5" />
              Browse Files
            </Button>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
