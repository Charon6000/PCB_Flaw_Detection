'use client'

import { useState, useRef } from "react";
import Image from "next/image";
import Loading from "./loading.js";
import ResultContainer from "./ResultContainer.js"

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:5000/";

const delay = (time) => {
    return new Promise((resolve) => {
        setTimeout(resolve, time);
    });
}

export default function UploadComponent() {
    const [selectedFiles, setSelectedFiles] = useState([]);
    const [loading, setLoading] = useState(false);
    const [results, setResults] = useState([]);
    const fileInputRef = useRef(null);

    const handleChange = (e) => {
        setSelectedFiles(prev => [...prev, ...Array.from(e.target.files)]);
    };

    const handleTryAgain = () => {
        setLoading(false);
        setResults([]);
        setSelectedFiles([]);
    }

    const handleUpload = async () => {
        if (selectedFiles.length === 0) return;

        try {
            setLoading(true);

            const results = [];

            for (let i = 0; i < selectedFiles.length; i++) {
                const form = new FormData();
                form.append("files", selectedFiles[i]);
                const res = await fetch(API_URL, {
                    method: "POST",
                    body: form,
                });
                const json = await res.json();
                results.push(json);
            }

            await delay(3000);

            setLoading(false);

            setResults(results);

            // setResults([{
            //     "file_name": "rhino1.jpg",
            //     "mouse_bite": 1,
            //     "spur": 0,
            //     "missing_hole": 1,
            //     "short": 1,
            //     "opencircut": 0,
            //     "spurious_copper": 1,
            // }, {
            //     "file_name": "rhino2.jpg",
            //     "mouse_bite": 1,
            //     "spur": 1,
            //     "missing_hole": 1,
            //     "short": 1,
            //     "opencircut": 1,
            //     "spurious_copper": 1,
            // }, {
            //     "file_name": "rhino3.jpg",
            //     "mouse_bite": 1,
            //     "spur": 1,
            //     "missing_hole": 1,
            //     "short": 1,
            //     "opencircut": 1,
            //     "spurious_copper": 1,
            // }, {
            //     "file_name": "rhino.jpg",
            //     "mouse_bite": 1,
            //     "spur": 1,
            //     "missing_hole": 1,
            //     "short": 1,
            //     "opencircut": 1,
            //     "spurious_copper": 1,
            // }, {
            //     "file_name": "rhino5.jpg",
            //     "mouse_bite": 1,
            //     "spur": 1,
            //     "missing_hole": 1,
            //     "short": 1,
            //     "opencircut": 1,
            //     "spurious_copper": 1,
            // }]);
        } catch (err) {
            console.error("Upload error:", err);
            alert("Upload failed");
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
                                                <p className="text-xs text-[#7b7b7b] dark:text-[#9b9b9b]">jpg, jpeg, png (MAX.14MB)</p>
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
                                                <div key={idx} className="flex flex-col items-center text-center">
                                                    <Image
                                                        src={URL.createObjectURL(file)}
                                                        width={80}
                                                        height={80}
                                                        alt={file.name}
                                                        className="w-20 h-20 object-cover rounded mb-2"
                                                    />
                                                    <p className="text-xs truncate w-full max-w-[80px]">{file.name}</p>
                                                    <p className="text-[10px] text-gray-400">{(file.size / 1024).toFixed(2)} KB</p>
                                                </div>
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

                                <div className="text-center mb-10">
                                    <button
                                        className="py-3 w-full bg-[blue] text-white rounded-lg text-center align-middle hover:bg-blue-700 transition-colors"
                                        onClick={handleUpload}>
                                        Submit
                                    </button>
                                </div>
                            </div>
                        </div>
                        : <ResultContainer selectedFiles={selectedFiles} results={results} handleTryAgain={handleTryAgain} />
                    }
                </div>
                : <Loading isLoading={loading} />
            }
        </div>
    );
}