'use client'

import { useEffect, useState, useRef } from "react";
import Image from "next/image";
import Loading from "./loading.js";
import ResultContainer from "./ResultContainer.js"

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:5000/";

// Adres endpointu klasyfikacji z parametrem ?model=<id> wybranego modelu.
const uploadUrl = (modelId) => {
    const url = new URL(API_URL);
    if (modelId) url.searchParams.set("model", modelId);
    return url.toString();
};

// Miniatura wybranego pliku. Adres blob tworzymy raz (a nie przy każdym renderze).
function Thumb({ file }) {
    const [src] = useState(() => URL.createObjectURL(file));
    return (
        <div className="flex flex-col items-center text-center">
            <Image
                src={src}
                width={80}
                height={80}
                alt={file.name}
                className="w-20 h-20 object-cover rounded mb-2"
            />
            <p className="text-xs truncate w-full max-w-[80px]">{file.name}</p>
            <p className="text-[10px] text-gray-400">{(file.size / 1024).toFixed(2)} KB</p>
        </div>
    );
}

function ModelSelect({ models, value, onChange, disabled, failed }) {
    if (failed) {
        return <p className="text-xs text-center text-gray-400">Could not load the model list, the default model will be used.</p>;
    }
    if (models.length === 0) return null;

    const current = models.find((m) => m.id === value);
    return (
        <div className="p-3 bg-white border border-gray-300 rounded-lg">
            <label htmlFor="model-select" className="block mb-1 text-xs font-medium text-gray-600">Model</label>
            <select
                id="model-select"
                value={value}
                onChange={(e) => onChange(e.target.value)}
                disabled={disabled}
                className="w-full p-2 text-sm bg-white text-gray-800 border border-gray-300 rounded-md"
            >
                {models.map((m) => (
                    <option key={m.id} value={m.id}>{m.name}</option>
                ))}
            </select>
            {current?.description && <p className="mt-1 text-xs text-gray-500">{current.description}</p>}
        </div>
    );
}

export default function UploadComponent() {
    const [selectedFiles, setSelectedFiles] = useState([]);
    const [loading, setLoading] = useState(false);
    const [results, setResults] = useState([]);
    const [models, setModels] = useState([]);
    const [modelId, setModelId] = useState("");
    const [modelsFailed, setModelsFailed] = useState(false);
    const [usedModelName, setUsedModelName] = useState("");
    const [uploadError, setUploadError] = useState("");
    const fileInputRef = useRef(null);

    // Lista modeli z backendu (GET /models). Pokazujemy tylko te, których plik istnieje.
    useEffect(() => {
        const controller = new AbortController();
        fetch(new URL("models", API_URL).toString(), { signal: controller.signal })
            .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
            .then((data) => {
                const available = data.models.filter((m) => m.available);
                setModels(available);
                setModelId(available.some((m) => m.id === data.default) ? data.default : available[0]?.id ?? "");
            })
            .catch((err) => {
                if (err.name !== "AbortError") setModelsFailed(true);
            });
        return () => controller.abort();
    }, []);

    const handleChange = (e) => {
        setSelectedFiles(prev => [...prev, ...Array.from(e.target.files)]);
    };

    const handleTryAgain = () => {
        setLoading(false);
        setResults([]);
        setSelectedFiles([]);
        setUploadError("");
    }

    const handleUpload = async () => {
        if (selectedFiles.length === 0) return;

        setUploadError("");
        setLoading(true);

        try {
            const collected = [];

            for (const file of selectedFiles) {
                const form = new FormData();
                form.append("files", file);
                const res = await fetch(uploadUrl(modelId), { method: "POST", body: form });
                const json = await res.json().catch(() => ({}));
                // Błąd serwera pokazujemy przy konkretnym pliku, reszta zdjęć jest nadal klasyfikowana.
                collected.push(res.ok ? json : { file_name: file.name, error: json.error || `Server error (HTTP ${res.status})` });
            }

            setUsedModelName(models.find((m) => m.id === modelId)?.name ?? "");
            setResults(collected);
        } catch (err) {
            console.error("Upload error:", err);
            setUploadError("Could not reach the server. Is the backend running?");
        } finally {
            setLoading(false);
        }
    };

    return (
        <div>
            {!loading
                ? <div>
                    {(results.length == 0)
                        ?
                        <div className="flex justify-center items-center pt-20">
                            <div className="flex flex-col gap-y-4">
                                {selectedFiles.length === 0 && (
                                    <div className="flex items-center justify-center w-full">
                                        <label
                                            htmlFor="dropzone-file"
                                            className="flex flex-col items-center justify-center w-[440px] h-[360px] p-4 border-2 border-gray-300 border-dashed rounded-lg cursor-pointer bg-[#ffffff] hover:bg-[#f9f9f9]"
                                        >
                                            <div className="flex flex-col items-center justify-center pt-5 pb-6">
                                                <svg className="w-8 h-8 mb-4 text-[#7b7b7b] dark:text-[#9b9b9b]" aria-hidden="true" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 20 16">
                                                    <path stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M13 13h3a3 3 0 0 0 0-6h-.025A5.56 5.56 0 0 0 16 6.5 5.5 5.5 0 0 0 5.207 5.021C5.137 5.017 5.071 5 5 5a4 4 0 0 0 0 8h2.167M10 15V6m0 0L8 8m2-2 2 2" />
                                                </svg>
                                                <p className="mb-2 text-sm text-[#7b7b7b] dark:text-[#9b9b9b]"><span className="font-semibold">Click to upload</span></p>
                                                <p className="text-xs text-[#7b7b7b] dark:text-[#9b9b9b]">jpg, jpeg, png (MAX. 10MB)</p>
                                            </div>

                                            <input
                                                id="dropzone-file"
                                                ref={fileInputRef}
                                                type="file"
                                                onChange={handleChange}
                                                className="hidden"
                                                multiple
                                            />
                                        </label>
                                    </div>
                                )}

                                {selectedFiles.length > 0 && (
                                    <div
                                        className="p-4 w-[440px] h-[360px] border-2 border-white rounded-lg bg-black text-white cursor-pointer"
                                        onClick={() => fileInputRef.current.click()}
                                    >

                                        <div className="grid grid-cols-4 gap-4 w-full h-full overflow-auto p-2">

                                            {selectedFiles.map((file, idx) => (
                                                <Thumb key={`${file.name}-${idx}`} file={file} />
                                            ))}
                                        </div>
                                        <input
                                            ref={fileInputRef}
                                            type="file"
                                            onChange={handleChange}
                                            className="hidden"
                                            multiple
                                        />
                                    </div>
                                )}

                                <ModelSelect
                                    models={models}
                                    value={modelId}
                                    onChange={setModelId}
                                    disabled={loading}
                                    failed={modelsFailed}
                                />

                                {uploadError && (
                                    <p role="alert" className="text-sm text-center text-red-600">{uploadError}</p>
                                )}

                                <div className="text-center mb-10">
                                    <button
                                        className="py-3 w-full bg-[blue] text-white rounded-lg text-center align-middle hover:bg-blue-700 transition-colors"
                                        onClick={handleUpload}>
                                        Submit
                                    </button>
                                </div>
                            </div>
                        </div>
                        : <ResultContainer selectedFiles={selectedFiles} results={results} modelName={usedModelName} handleTryAgain={handleTryAgain} />
                    }
                </div>
                : <Loading isLoading={loading} />
            }
        </div>
    );
}