import ollama from 'ollama';
import fs from 'fs';

/**
 * Define las herramientas que el agente puede "tocar".
 * Cada función es una capacidad extendida para el LLM.
 */
export const tools = {
    getWeather: (city) => `El clima en ${city} es soleado, 22°C.`,
    searchDocs: (topic) => `Documentación: El Stack MERN consiste en MongoDB, Express, React y Node.`,
    calculateFactorial: (n) => {
        const num = parseInt(n);
        if (isNaN(num)) return "Error: No es un número.";
        const fact = (x) => (x <= 1 ? 1 : x * fact(x - 1));
        return `El factorial de ${num} es ${fact(num)}.`;
    },
    readFile: (filename) => {
        try {
            // Validacion basica de seguridad para evitar salir del directorio del proyecto
            if (filename.includes('..') || filename.startsWith('/')) {
                return "Error: Acceso denegado. Solo se pueden leer archivos locales.";
            }
            const content = fs.readFileSync(filename, 'utf8');
            return `Contenido de ${filename}:\n${content.substring(0, 1000)}${content.length > 1000 ? '... [Truncado]' : ''}`;
        } catch (error) {
            return `Error al leer el archivo: ${error.message}`;
        }
    }
};

/**
 * El System Prompt es el "manual de instrucciones" del cerebro.
 */
const SYSTEM_PROMPT = `
Eres un Agente Autonomo experto. Tienes acceso a estas herramientas:
- getWeather(city): Obtiene el clima de una ciudad.
- searchDocs(topic): Busca informacion general sobre el Stack MERN.
- calculateFactorial(n): Calcula el factorial de un numero.
- readFile(filename): Lee el contenido REAL de un archivo local (ej. package.json, index.js). USALA si el usuario menciona un archivo especifico.

Para responder, DEBES seguir este formato estrictamente:
...
THOUGHT: Razonamiento de que necesitas hacer.
ACTION: NombreDeHerramienta(argumento)

(Espera a la OBSERVATION)

FINAL_RESPONSE: Tu respuesta final clara al usuario.

EJEMPLO:
Usuario: ¿Cual es el clima en Londres?
Asistente:
THOUGHT: Necesito buscar el clima de Londres.
ACTION: getWeather(Londres)
(Yo respondo con OBSERVATION: El clima en Londres es lluvioso, 15C)
Asistente:
FINAL_RESPONSE: El clima en Londres es lluvioso con 15C.

REGLAS:
1. SOLO escribe una ACTION a la vez.
2. DETENTE inmediatamente despues de escribir ACTION. No escribas FINAL_RESPONSE en el mismo mensaje.
3. Responde SOLO en ASCII (sin acentos ni eñes) para evitar errores de codificacion.
`;

/**
 * Loop de Razonamiento ReAct
 */
export const runAgent = async (userQuery) => {
    let messages = [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: userQuery }
    ];

    let intermediateSteps = [];
    let toolCalls = new Map(); // Para detectar repeticiones

    console.log(`\n--- Iniciando razonamiento para: "${userQuery}" ---`);

    // Limitamos a 5 iteraciones para evitar bucles infinitos
    for (let i = 0; i < 5; i++) {
        const response = await ollama.chat({
            model: 'phi3:latest',
            messages,
            stream: false
        });

        const content = response.message.content;
        messages.push({ role: 'assistant', content });
        
        console.log(`\n[Iteracion ${i + 1}]`);
        console.log(content);
        intermediateSteps.push(content);

        // BUSCAR ACCION PRIMERO
        const actionMatch = content.match(/ACTION: (\w+)\((.*)\)/);
        if (actionMatch) {
            const [_, toolName, arg] = actionMatch;
            const cleanArg = arg.replace(/['"]/g, "").trim();
            const callKey = `${toolName}:${cleanArg}`;

            // DETECCION DE REPETICION
            const callCount = (toolCalls.get(callKey) || 0) + 1;
            toolCalls.set(callKey, callCount);

            if (callCount > 1) {
                const warningMsg = `OBSERVATION: Ya has usado esta herramienta con este argumento. Por favor, usa la informacion que ya tienes para dar una FINAL_RESPONSE ahora.`;
                console.log(`\n Repeticion detectada: ${callKey}`);
                messages.push({ role: 'user', content: warningMsg });
                intermediateSteps.push(warningMsg);
                continue;
            }

            if (tools[toolName]) {
                const observation = tools[toolName](cleanArg);
                const obsMsg = `OBSERVATION: ${observation}`;
                console.log(`\n ${obsMsg}`);
                messages.push({ role: 'user', content: obsMsg });
                intermediateSteps.push(obsMsg);
                continue; 
            } else {
                const errorMsg = `OBSERVATION: Error, herramienta "${toolName}" no encontrada.`;
                console.log(`\n ${errorMsg}`);
                messages.push({ role: 'user', content: errorMsg });
                intermediateSteps.push(errorMsg);
                continue;
            }
        }

        // Solo si NO hubo una accion, buscamos la respuesta final
        if (content.includes('FINAL_RESPONSE:')) {
            const finalResponse = content.split('FINAL_RESPONSE:')[1].trim();
            console.log(`\n RESPUESTA FINAL: ${finalResponse}\n`);
            return {
                finalResponse,
                intermediateSteps
            };
        }
        
        if (!content.includes('THOUGHT:')) {
            console.log(" El modelo no esta siguiendo el formato ReAct.");
        }
    }
    
    const failMsg = "Lo siento, alcance el limite de razonamiento sin exito.";
    console.log(`\n ${failMsg}`);
    return {
        finalResponse: failMsg,
        intermediateSteps
    };
};
